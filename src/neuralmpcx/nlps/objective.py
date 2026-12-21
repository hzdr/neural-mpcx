from typing import Any, Literal, Optional, TypeVar, Union

import casadi as cs
import numpy as np
import numpy.typing as npt
from joblib import Memory
from joblib.memory import MemorizedFunc

from ..core.solutions import Solution
from .constraints import HasConstraints

SymType = TypeVar("SymType", cs.SX, cs.MX)


def _solve_and_get_stats(
    solver: Union[cs.Function, MemorizedFunc], kwargs: dict[str, npt.ArrayLike]
) -> dict[str, Any]:
    """Internal utility to simultaneously run the solver and get its stats."""
    sol: dict[str, Any] = solver(**kwargs)
    sol["p"] = kwargs["p"]  # add to solution the parameters for which it was computed
    raw = solver.func if isinstance(solver, MemorizedFunc) else solver
    sol["stats"] = raw.stats()  # attach the solver stats
    return sol


def _pack_flat(
    mapping: dict[str, npt.ArrayLike],
    slices: list[tuple[str, int, int, int, int]],
    total_size: int,
    *,
    empty_shape: tuple[int, int] = (0, 1),
    default_zero: bool = False,
) -> cs.DM:
    """Pack a dict of parameter/variable values into a flat column DM in Fortran order."""
    if total_size == 0:
        return cs.DM(*empty_shape)
    buf = (
        np.zeros(total_size, dtype=float)
        if default_zero
        else np.empty(total_size, dtype=float)
    )
    for name, start, end, r, c in slices:
        if name not in mapping or start == end:
            continue
        val = mapping[name]
        if isinstance(val, (int, float, np.number)):
            buf[start:end] = float(val)
            continue
        arr = val.full() if isinstance(val, cs.DM) else np.asarray(val, dtype=float)
        if arr.ndim == 0 or (arr.size == 1 and arr.ndim <= 2):
            buf[start:end] = float(arr.reshape(()))
        elif arr.ndim == 1 and c == 1 and arr.shape[0] == r:
            buf[start:end] = arr
        elif arr.ndim == 2 and arr.shape == (r, c):
            buf[start:end] = arr[:, 0] if c == 1 else arr.ravel(order="F")
        else:
            raise ValueError(
                f"Incompatible shape {arr.shape} for '{name}'; "
                f"expected {(r, c)} or scalar."
            )
    return cs.DM(buf)


class HasObjective(HasConstraints[SymType]):
    r"""Class for creating an NLP problem with parameters, variables, constraints and an
    objective. It builds on top of :class:`HasConstraints`, which handles parameters,
    variables and constraints.

    Parameters
    ----------
    sym_type : {"SX", "MX"}, optional
        The CasADi symbolic variable type to use in the NLP, by default ``"SX"``.
    remove_redundant_x_bounds : bool, optional
        If ``True``, then redundant entries in :meth:`lbx` and :meth:`ubx` are removed
        when properties :meth:`h_lbx` and :meth:`h_ubx` are called. See these two
        properties for more details. By default, ``True``.
    cache : joblib.Memory, optional
        Optional cache to avoid computing the same exact NLP more than once. By default,
        no caching occurs.
    name : str, optional
        Name of the NLP scheme. If ``None``, it is automatically assigned.

    Notes
    -----
    Constraints are internally handled in their canonical form, i.e., :math:`g(x,p) = 0`
    and :math:`h(x,p) \leq 0`. The objective :math:`f(x,p)` is always a scalar function
    to be minimized.
    """

    def __init__(
        self,
        sym_type: Literal["SX", "MX"] = "SX",
        remove_redundant_x_bounds: bool = True,
        cache: Optional[Memory] = None,
        name: Optional[str] = None,
    ) -> None:
        super().__init__(sym_type, remove_redundant_x_bounds)
        self.name = name
        self._f: Optional[SymType] = None
        self._solver: Optional[Union[cs.Function, MemorizedFunc]] = None
        self._solver_type: str = "ipopt"
        self._problem_type: Literal["auto", "nlp", "conic"] = "auto"
        self._solver_opts: dict[str, Any] = {}
        self._cache: Optional[Memory] = cache
        self._failures = 0
        self._par_slices: list[tuple[str, int, int, int, int]] = []
        self._var_slices: list[tuple[str, int, int, int, int]] = []
        self._dual_slices: list[
            tuple[str, Literal["lb", "ub", "g", "h"], int, int, int, int]
        ] = []
        self._lbg: npt.NDArray[np.floating] = np.empty(0, dtype=float)
        self._all_vars_sym: Optional[SymType] = None

    @property
    def f(self) -> Optional[SymType]:
        """Gets the objective of the NLP scheme, which is ``None`` if not set previously
        set via the :meth:`minimize` method."""
        return self._f

    @property
    def solver(self) -> Optional[cs.Function]:
        """Gets the NLP optimization solver. Can be ``None``, if the solver is not set
        with method :meth:`init_solver`."""
        if self._solver is None:
            return None
        return (
            self._solver.func
            if isinstance(self._solver, MemorizedFunc)
            else self._solver
        )

    @property
    def solver_opts(self) -> dict[str, Any]:
        """Gets the NLP optimization solver options. The dict is empty, if the solver
        options are not set with method :meth:`init_solver`."""
        return self._solver_opts

    @property
    def failures(self) -> int:
        """Gets the cumulative number of failures of the NLP solver."""
        return self._failures

    def init_solver(
        self,
        opts: Optional[dict[str, Any]] = None,
        solver: str = "ipopt",
        type: Literal["auto", "nlp", "conic"] = "auto",
    ) -> None:
        """Initializes the solver for this NLP with the given options.

        Parameters
        ----------
        opts : dict[str, Any], optional
            Options to be passed to the CasADi interface to the solver.
        solver : str, optional
            Type of solver to instantiate. For example, ``"ipopt"`` and ``"sqpmethod"``
            trigger the instantiation of an NLP problem, while, e.g., ``"qrqp"``,
            ``"osqp"``, and ``"qpoases"`` of a conic one. However, the solver type can
            be overruled with the ``type`` argument. By default, ``"ipopt"`` is
            selected.
        type : "auto", "nlp", "conic", optional
            Type of problem to instantiate. If ``"nlp"``, then the problem is forced to
            be instantiated with :func:`casadi.nlpsol`. If ``"conic"``, then
            :func:`casadi.qpsol` is forced instead. If ``"auto"``, then the problem type
            is selected automatically.

        Raises
        ------
        RuntimeError
            Raises if the objective has not yet been specified with :meth:`minimize`.
        """
        if type == "conic" or (type == "auto" and cs.has_conic(solver)):
            func = cs.qpsol
        elif type == "nlp" or (type == "auto" and cs.has_nlpsol(solver)):
            func = cs.nlpsol
        elif type not in ("auto", "nlp", "conic"):
            raise ValueError(f"unknown problem type: '{type}'")
        else:
            raise RuntimeError(f"'{solver}' plugin not found in either conic or nlp")
        if self._f is None:
            raise RuntimeError("NLP objective not set.")

        opts = {} if opts is None else opts.copy()
        con = cs.vertcat(self._g, self._h)
        problem = {"x": self._x, "p": self._p, "g": con, "f": self._f}
        solver_func = func(f"solver_{solver}_{self.name}", solver, problem, opts)
        if self._cache is not None and self._cache.location is not None:
            self._solver = self._cache.cache(solver_func)
        else:
            self._solver = solver_func
        self._solver_type = solver
        self._problem_type = type
        self._solver_opts = opts
        self._build_layout()

    def _build_layout(self) -> None:
        """Precompute parameter, variable and dual slices and static solver vectors."""
        par_slices: list[tuple[str, int, int, int, int]] = []
        offset = 0
        for name, par in self._pars.items():
            r, c = par.shape
            size = r * c
            par_slices.append((name, offset, offset + size, r, c))
            offset += size
        self._par_slices = par_slices

        var_slices: list[tuple[str, int, int, int, int]] = []
        offset = 0
        for name, var in self._vars.items():
            r, c = var.shape
            size = r * c
            var_slices.append((name, offset, offset + size, r, c))
            offset += size
        self._var_slices = var_slices

        dual_slices: list[
            tuple[str, Literal["lb", "ub", "g", "h"], int, int, int, int]
        ] = []
        off_lb = off_ub = off_g = off_h = 0
        for name, var in self._dual_vars.items():
            r, c = var.shape
            size = r * c
            if name.startswith("lam_lb"):
                dual_slices.append((name, "lb", off_lb, off_lb + size, r, c))
                off_lb += size
            elif name.startswith("lam_ub"):
                dual_slices.append((name, "ub", off_ub, off_ub + size, r, c))
                off_ub += size
            elif name.startswith("lam_g"):
                dual_slices.append((name, "g", off_g, off_g + size, r, c))
                off_g += size
            elif name.startswith("lam_h"):
                dual_slices.append((name, "h", off_h, off_h + size, r, c))
                off_h += size
            else:
                raise RuntimeError(f"unknown dual variable type {name}")
        self._dual_slices = dual_slices

        self._lbg = np.concatenate((np.zeros(self.ng), np.full(self.nh, -np.inf)))
        self._all_vars_sym = cs.vertcat(
            self._x, self._lam_g, self._lam_h, self._lam_lbx, self._lam_ubx, self._p
        )

    def refresh_solver(self) -> None:
        """Refresh and resets the internal solver function (with the same options, if
        previously set)."""
        if self._solver is not None:
            self.init_solver(self._solver_opts, self._solver_type, self._problem_type)

    def minimize(self, objective: SymType) -> None:
        """Sets the objective function to be minimized.

        Parameters
        ----------
        objective : casadi SX or MX
            A Symbolic variable dependent only on the NLP variables and parameters that
            needs to be minimized.

        Raises
        ------
        ValueError
            Raises if the objective is not scalar.
        """
        if not objective.is_scalar():
            raise ValueError("Objective must be scalar.")
        self._f = objective
        self.refresh_solver()

    def parameter(self, *args, **kwargs):
        out = super().parameter(*args, **kwargs)
        self.refresh_solver()
        return out

    def variable(self, *args, **kwargs):
        out = super().variable(*args, **kwargs)
        self.refresh_solver()
        return out

    def constraint(self, *args, **kwargs):
        out = super().constraint(*args, **kwargs)
        self.refresh_solver()
        return out

    def remove_variable_bounds(self, *args, **kwargs) -> None:
        super().remove_variable_bounds(*args, **kwargs)
        if self._solver is not None:
            self._build_layout()

    def solve(
        self,
        pars: Optional[dict[str, npt.ArrayLike]] = None,
        vals0: Optional[dict[str, npt.ArrayLike]] = None,
        lam_x0: Optional[Union[npt.ArrayLike, cs.DM]] = None,
        lam_g0: Optional[Union[npt.ArrayLike, cs.DM]] = None,
    ) -> Solution[SymType]:
        """Solves the NLP optimization problem.

        Parameters
        ----------
        pars : dict[str, array_like], optional
            Dictionary or structure containing, for each parameter in the NLP scheme,
            the corresponding numerical value. Can be `None` if no parameters are
            present.
        vals0 : dict[str, array_like], optional
            Dictionary or structure containing, for each variable in the NLP scheme, the
            corresponding initial guess. By default, initial guesses are not passed to
            the solver.
        lam_x0 : array_like or casadi.DM, optional
            Initial guess for the variable-bound multipliers ``lam_x``.
        lam_g0 : array_like or casadi.DM, optional
            Initial guess for the constraint multipliers ``lam_g``.

        Returns
        -------
        sol : Solution
            A solution object containing all the information.

        Raises
        ------
        RuntimeError
            Raises if the solver is un-initialized (see :meth:`init_solver`); or if not
            all the parameters are not provided with a numerical value.
        """
        if self._solver is None:
            raise RuntimeError("Solver uninitialized.")
        base_kwargs: dict[str, Any] = {
            "lbx": self._lbx.data,
            "ubx": self._ubx.data,
            "lbg": self._lbg,
            "ubg": 0,
        }
        if lam_x0 is not None:
            base_kwargs["lam_x0"] = lam_x0
        if lam_g0 is not None:
            base_kwargs["lam_g0"] = lam_g0
        kwargs = self._process_pars_and_vals0(base_kwargs, pars, vals0)
        sol_with_stats = _solve_and_get_stats(self._solver, kwargs)
        solution = self._process_solver_sol(sol_with_stats)
        self._failures += not solution.success
        return solution

    def _process_pars_and_vals0(
        self,
        kwargs: dict[str, npt.ArrayLike],
        pars: Optional[dict[str, npt.ArrayLike]],
        vals0: Optional[dict[str, npt.ArrayLike]],
    ) -> dict[str, npt.ArrayLike]:
        """Internal utility to convert pars and initial-val dicts to solver kwargs."""
        if pars is None:
            pars = {}
        if parsdiff := self._pars.keys() - pars.keys():
            raise RuntimeError(
                "Trying to solve the NLP with unspecified parameters: "
                + ", ".join(parsdiff)
                + "."
            )
        kwargs["p"] = _pack_flat(
            pars,
            self._par_slices,
            self.np,
            empty_shape=self._p.shape,
            default_zero=False,
        )
        if vals0 is not None:
            kwargs["x0"] = _pack_flat(
                vals0,
                self._var_slices,
                self.nx,
                empty_shape=self._x.shape,
                default_zero=True,
            )
        return kwargs

    def _process_solver_sol(self, sol: dict[str, Any]) -> Solution:
        """Internal utility to convert the solver sol dict to a :class:`Solution`
        instance."""
        f = float(sol["f"])
        sol_x = sol["x"]
        sol_p = sol["p"]
        sol_lam_x = sol["lam_x"]
        sol_lam_g = sol["lam_g"]

        vars = self.variables.copy()
        vals = {
            name: (
                cs.DM(r, c)
                if start == end
                else (
                    sol_x[start:end] if c == 1 else cs.reshape(sol_x[start:end], r, c)
                )
            )
            for name, start, end, r, c in self._var_slices
        }

        dual_vars = self.dual_variables.copy()
        dual_slices = tuple(self._dual_slices)
        ng = self.ng
        lbx_idx = self.nonmasked_lbx_idx
        ubx_idx = self.nonmasked_ubx_idx
        all_vars_sym = self._all_vars_sym
        split_cache: Optional[tuple[cs.DM, cs.DM, cs.DM, cs.DM]] = None

        def _get_split_duals() -> tuple[cs.DM, cs.DM, cs.DM, cs.DM]:
            nonlocal split_cache
            if split_cache is None:
                lam_lbx = -cs.fmin(sol_lam_x, 0)[lbx_idx, :]
                lam_ubx = cs.fmax(sol_lam_x, 0)[ubx_idx, :]
                lam_g = sol_lam_g[:ng, :]
                lam_h = sol_lam_g[ng:, :]
                split_cache = (lam_lbx, lam_ubx, lam_g, lam_h)
            return split_cache

        def _build_dual_vals() -> dict[str, cs.DM]:
            lam_lbx, lam_ubx, lam_g, lam_h = _get_split_duals()
            vecs = {"lb": lam_lbx, "ub": lam_ubx, "g": lam_g, "h": lam_h}
            out: dict[str, cs.DM] = {}
            for name, group, start, end, r, c in dual_slices:
                if start == end:
                    out[name] = cs.DM(r, c)
                else:
                    seg = vecs[group][start:end]
                    out[name] = seg if c == 1 else cs.reshape(seg, r, c)
            return out

        def _build_all_vals() -> cs.DM:
            lam_lbx, lam_ubx, lam_g, lam_h = _get_split_duals()
            return cs.vertcat(sol_x, lam_g, lam_h, lam_lbx, lam_ubx, sol_p)

        return Solution(
            f,
            vars,
            vals,
            dual_vars,
            _build_dual_vals,
            sol["stats"],
            None,
            lam_x=sol_lam_x,
            lam_g=sol_lam_g,
            _all_vars=all_vars_sym,
            _all_vals=_build_all_vals,
        )
