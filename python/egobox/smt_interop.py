"""Import of hierarchical design spaces declared with SMT or adsg-core"""

from __future__ import annotations

from typing import Any

from .egobox import DesignSpace, XSpec, XType

__all__ = ["from_smt"]


def from_smt(design_space: Any) -> DesignSpace:
    """Convert a design space declared with SMT, or an adsg-core graph, to a `DesignSpace`.

    Accepted inputs:

    - `smt.design_space.DesignSpace`: variables and decreed variables;
    - `ConfigSpaceDesignSpaceImpl` and `AdsgDesignSpaceImpl` of the
      `smt_design_space_ext` package: variables, decreed variables, value
      constraints, and order relations between continuous variables
      (`add_value_constraint(i, "<", j, ">")`, which becomes `at_least(i, j)`);
    - an adsg-core graph (`ADSG`), converted by `smt_design_space_ext` first.

    Variables are converted as follows:

    - `FloatVariable` and `IntegerVariable`: FLOAT and INT with the same bounds;
    - `CategoricalVariable`: ENUM, points holding the index of the category in
      its `values`, as in SMT;
    - `OrdinalVariable`: ORD whose levels are the values when they are all
      numbers, their indices otherwise. Points then hold the value, whereas
      SMT points hold its index.

    Variables are named `x0`, `x1`, ... as in SMT, or after the design variables
    of an adsg-core graph. Excluded variables are set to their lower bound by
    `DesignSpace.correct()`, whereas SMT sets a FLOAT to the middle of its bounds.

    Parameters
    ----------
    design_space : SMT design space or adsg-core graph
        the design space to convert; SMT, smt_design_space_ext and adsg-core are
        not dependencies of egobox, only the given object is read

    Returns
    -------
    DesignSpace
        the equivalent egobox design space

    Raises
    ------
    TypeError
        when the object is not a design space of a supported kind
    ValueError
        when a declaration has no egobox equivalent, or is rejected by
        `DesignSpace` (e.g. an order relation leaving no room)

    Examples
    --------
    >>> from smt.design_space import DesignSpace, FloatVariable, IntegerVariable
    >>> import egobox as egx
    >>> smt_ds = DesignSpace([IntegerVariable(0, 2), FloatVariable(0.5, 2.0)])
    >>> smt_ds.declare_decreed_var(decreed_var=1, meta_var=0, meta_value=[1, 2])
    >>> egx.from_smt(smt_ds).n_valid()
    3
    """
    names = None
    if _is_adsg(design_space):
        design_space, names = _from_adsg(design_space)
    elif getattr(design_space, "graph_proc", None) is not None:
        # AdsgDesignSpaceImpl: names of the variables of its graph
        names = _adsg_names(design_space.graph_proc)
    variables = getattr(design_space, "design_variables", None)
    config_space = getattr(design_space, "_cs", None)
    meta_vars = getattr(design_space, "_meta_vars", None)
    if variables is None or (config_space is None and meta_vars is None):
        raise TypeError(
            "expected an SMT design space or an adsg-core graph, "
            f"got {type(design_space).__name__}"
        )
    variables = list(variables)
    ds = DesignSpace([_xspec(v) for v in variables], names=names)
    if config_space is not None:
        _declare_from_config_space(ds, config_space, variables)
    else:
        _declare_from_meta_vars(ds, meta_vars, variables)
    return ds


def _kind(variable: Any) -> str:
    """Class name of an SMT design variable"""
    return type(variable).__name__


def _ord_levels(variable: Any) -> list[float]:
    """Levels of an SMT ordinal variable: its values when they are all numbers,
    their indices otherwise"""
    try:
        return [float(v) for v in variable.values]
    except (TypeError, ValueError):
        return [float(i) for i in range(len(variable.values))]


def _xspec(variable: Any) -> XSpec:
    kind = _kind(variable)
    if kind == "FloatVariable":
        return XSpec(XType.FLOAT, [float(variable.lower), float(variable.upper)])
    if kind == "IntegerVariable":
        return XSpec(XType.INT, [float(variable.lower), float(variable.upper)])
    if kind == "CategoricalVariable":
        return XSpec(XType.ENUM, [float(len(variable.values))])
    if kind == "OrdinalVariable":
        return XSpec(XType.ORD, _ord_levels(variable))
    raise ValueError(f"unsupported SMT design variable: {variable!r}")


def _from_index(variable: Any, index: Any) -> float:
    """egobox value of a discrete SMT variable given as SMT encodes it in
    points: the integer itself, or the level index"""
    kind = _kind(variable)
    if kind == "IntegerVariable":
        return float(index)
    if kind == "CategoricalVariable":
        return float(int(index))
    if kind == "OrdinalVariable":
        return _ord_levels(variable)[int(index)]
    raise ValueError(f"continuous variable {variable!r} cannot take discrete values")


def _from_value(variable: Any, value: Any) -> float:
    """egobox value of a discrete SMT variable given by value, as ConfigSpace
    holds it: an integer, a category, an ordinal value"""
    if _kind(variable) == "IntegerVariable":
        return float(int(value))
    values = getattr(variable, "values", None)
    if values is None:
        raise ValueError(
            f"continuous variable {variable!r} cannot take discrete values"
        )
    if value in values:
        index = list(values).index(value)
    else:
        labels = [str(v) for v in values]
        if str(value) not in labels:
            raise ValueError(f"{value!r} is not a value of {variable!r}")
        index = labels.index(str(value))
    return _from_index(variable, index)


def _var_index(name: str) -> int:
    """Index of a ConfigSpace parameter of SMT, named `x{index}`"""
    return int(name[1:])


def _declare_from_meta_vars(
    ds: DesignSpace, meta_vars: dict, variables: list[Any]
) -> None:
    """Decreed variables of an `smt.design_space.DesignSpace`, kept as
    `{meta: {encoded value: [decreed, ...]}}`"""
    for meta, decrees in meta_vars.items():
        values_of: dict[int, list[float]] = {}
        for value, decreed_vars in decrees.items():
            for decreed in decreed_vars:
                values_of.setdefault(decreed, []).append(
                    _from_index(variables[meta], value)
                )
        for decreed, values in values_of.items():
            ds.decreed_var(decreed, meta, values)


def _condition_values(condition: Any) -> list[Any]:
    kind = type(condition).__name__
    if kind == "EqualsCondition":
        return [condition.value]
    if kind == "InCondition":
        values = condition.values
        return [values] if isinstance(values, str) else list(values)
    raise ValueError(f"unsupported ConfigSpace condition {kind}: {condition}")


def _clause_values(clause: Any) -> tuple[int, list[Any]]:
    kind = type(clause).__name__
    var = _var_index(clause.hyperparameter.name)
    if kind == "ForbiddenEqualsClause":
        return var, [clause.value]
    if kind == "ForbiddenInClause":
        return var, list(clause.values)
    raise ValueError(f"unsupported ConfigSpace forbidden clause {kind}: {clause}")


def _declare_from_config_space(
    ds: DesignSpace, config_space: Any, variables: list[Any]
) -> None:
    """Declarations of a ConfigSpace-based SMT design space"""
    for condition in config_space.conditions:
        kind = type(condition).__name__
        # A conjunction of conditions on one variable: several decrees, ANDed
        parts = condition.components if kind == "AndConjunction" else [condition]
        for part in parts:
            if type(part).__name__ not in ("EqualsCondition", "InCondition"):
                raise ValueError(
                    f"unsupported ConfigSpace condition {type(part).__name__}: {part}"
                )
            decreed = _var_index(part.child.name)
            meta = _var_index(part.parent.name)
            values = [_from_value(variables[meta], v) for v in _condition_values(part)]
            ds.decreed_var(decreed, meta, values)

    for forbidden in config_space.forbidden_clauses:
        kind = type(forbidden).__name__
        if kind == "ForbiddenAndConjunction" and len(forbidden.components) == 2:
            (var1, values1), (var2, values2) = (
                _clause_values(c) for c in forbidden.components
            )
            ds.forbid(
                var1,
                [_from_value(variables[var1], v) for v in values1],
                var2,
                [_from_value(variables[var2], v) for v in values2],
            )
        elif kind == "ForbiddenLessThanRelation":
            # left < right is forbidden: left >= right
            ds.at_least(
                _var_index(forbidden.left.name), _var_index(forbidden.right.name), 0.0
            )
        else:
            raise ValueError(
                f"unsupported ConfigSpace forbidden clause {kind}: {forbidden}"
            )


def _is_adsg(obj: Any) -> bool:
    """Whether `obj` is an adsg-core graph, without importing adsg-core"""
    # ADSG is an alias of DSG in recent adsg-core versions
    return any(
        cls.__name__ in ("ADSG", "DSG") and cls.__module__ == "adsg_core.graph.adsg"
        for cls in type(obj).__mro__
    )


def _adsg_names(graph_processor: Any) -> list[str] | None:
    """Names of the design variables of an adsg-core graph, `None` when they
    can't name the variables (empty or used twice)"""
    names = [str(v.name) for v in graph_processor.all_des_vars]
    if all(names) and len(set(names)) == len(names):
        return names
    return None


def _from_adsg(adsg: Any) -> tuple[Any, list[str] | None]:
    """SMT design space of an adsg-core graph, converted by
    smt_design_space_ext, and the names of its variables in the same order"""
    try:
        from adsg_core import GraphProcessor
        from smt_design_space_ext.adsg_ds_imp import ensure_design_space
    except ImportError as err:
        raise ImportError(
            "converting an adsg-core graph requires smt_design_space_ext"
        ) from err
    design_space = ensure_design_space(design_space=adsg)
    return design_space, _adsg_names(GraphProcessor(adsg))
