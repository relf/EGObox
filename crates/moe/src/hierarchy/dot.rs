//! Graphviz (DOT) export of the role graph

use super::{Condition, DesignSpace, Role};
use crate::xtypes::XType;
use std::fmt::Write;

impl DesignSpace {
    /// The role graph of the design space in the Graphviz DOT language, to be
    /// rendered with `dot -Tpng` for instance.
    ///
    /// - Each variable is a box labelled with its name and type. Its fill colour
    ///   gives its role: white when neutral, light blue when meta, light yellow
    ///   when decreed, pale green when both. A partially decreed variable has a
    ///   double border.
    /// - Each decree is an arc from the meta variable to the decreed one,
    ///   labelled with the values (`in [1, 2]`) or the interval (`< 200`,
    ///   `[0.2, 0.6)`) of the condition. And/Or conditions are intermediate
    ///   `and`/`or` nodes, as in Fig. 7 of the reference.
    /// - Each value constraint is a dashed line between the two variables,
    ///   labelled with the forbidden values of the first and the second one.
    /// - Each order relation ([`at_least`](DesignSpace::at_least)) is a dotted
    ///   arc from the bounding variable to the bounded one, labelled with the
    ///   offset.
    ///
    /// # Example
    ///
    /// ```
    /// use egobox_moe::{DesignSpace, XType};
    ///
    /// let mut ds = DesignSpace::named(&[("m", XType::Int(0, 2)), ("r", XType::Float(0.5, 2.))])?;
    /// ds.decreed_var("r", "m", &[1., 2.])?;
    /// let dot = ds.to_dot();
    /// assert!(dot.contains(r#"v0 -> v1 [label="in [1, 2]"];"#));
    /// # Ok::<(), egobox_moe::MoeError>(())
    /// ```
    pub fn to_dot(&self) -> String {
        let mut out = String::new();
        // Writing to a String cannot fail
        let _ = self.write_dot(&mut out);
        out
    }

    fn write_dot(&self, out: &mut String) -> std::fmt::Result {
        writeln!(out, "digraph design_space {{")?;
        writeln!(out, "  node [shape=box, style=filled];")?;
        for (i, xtype) in self.xtypes.iter().enumerate() {
            let role = self.role(i);
            let color = match (role.contains(Role::META), role.contains(Role::DECREED)) {
                (false, false) => "white",
                (true, false) => "lightblue",
                (false, true) => "lightyellow",
                (true, true) => "palegreen",
            };
            let peripheries = if role.contains(Role::PARTIALLY_DECREED) {
                2
            } else {
                1
            };
            writeln!(
                out,
                "  v{i} [label=\"{}\\n{}\", fillcolor={color}, peripheries={peripheries}];",
                escape(&self.names[i]),
                xtype_label(xtype)
            )?;
        }
        let mut junctions = 0;
        for (i, condition) in self.conditions.iter().enumerate() {
            if let Some(condition) = condition {
                write_condition(out, condition, &format!("v{i}"), &mut junctions)?;
            }
        }
        for c in &self.constraints {
            writeln!(
                out,
                "  v{} -> v{} [dir=none, style=dashed, label=\"forbid [{}] / [{}]\"];",
                c.var1,
                c.var2,
                values_label(&c.values1),
                values_label(&c.values2)
            )?;
        }
        for r in &self.orders {
            let label = if r.offset == 0. {
                ">=".to_string()
            } else {
                format!(">= {:+}", r.offset)
            };
            writeln!(
                out,
                "  v{} -> v{} [style=dotted, label=\"{label}\"];",
                r.other, r.var
            )?;
        }
        writeln!(out, "}}")
    }
}

/// Write the arcs of `condition` towards the node `target`, with an
/// intermediate node for each And/Or
fn write_condition(
    out: &mut String,
    condition: &Condition,
    target: &str,
    junctions: &mut usize,
) -> std::fmt::Result {
    match condition {
        Condition::In { var, values } => writeln!(
            out,
            "  v{var} -> {target} [label=\"in [{}]\"];",
            values_label(values)
        ),
        Condition::InRange { var, lower, upper } => {
            let label = match (lower, upper) {
                (Some(a), Some(b)) => format!("[{a}, {b})"),
                (Some(a), None) => format!(">= {a}"),
                (None, Some(b)) => format!("< {b}"),
                (None, None) => "included".to_string(),
            };
            writeln!(out, "  v{var} -> {target} [label=\"{label}\"];")
        }
        Condition::And(cs) | Condition::Or(cs) => {
            let op = if matches!(condition, Condition::And(_)) {
                "and"
            } else {
                "or"
            };
            let id = format!("c{junctions}");
            *junctions += 1;
            writeln!(out, "  {id} [label=\"{op}\", shape=ellipse, style=solid];")?;
            for c in cs {
                write_condition(out, c, &id, junctions)?;
            }
            writeln!(out, "  {id} -> {target};")
        }
    }
}

/// Type and bounds of a variable, as in Python's `repr`
fn xtype_label(xtype: &XType) -> String {
    match xtype {
        XType::Float(lb, ub) => format!("FLOAT [{lb}, {ub}]"),
        XType::Int(lb, ub) => format!("INT [{lb}, {ub}]"),
        XType::Ord(levels) => format!("ORD [{}]", values_label(levels)),
        XType::Enum(n) => format!("ENUM({n})"),
    }
}

fn values_label(values: &[f64]) -> String {
    values
        .iter()
        .map(|v| v.to_string())
        .collect::<Vec<_>>()
        .join(", ")
}

/// Escape a name for a quoted DOT string
fn escape(name: &str) -> String {
    name.replace('\\', "\\\\").replace('"', "\\\"")
}

#[cfg(test)]
mod tests {
    use crate::hierarchy::tests::hybrid_electric_threshold;
    use crate::{DesignSpace, XType};

    #[test]
    fn test_to_dot() {
        let ds = hybrid_electric_threshold();
        let dot = ds.to_dot();
        let lines: Vec<&str> = dot.lines().map(str::trim).collect();
        let expected = [
            "digraph design_space {",
            r#"v0 [label="source\nENUM(3)", fillcolor=lightblue, peripheries=1];"#,
            r#"v1 [label="reserve\nFLOAT [100, 300]", fillcolor=palegreen, peripheries=1];"#,
            r#"v2 [label="battery\nFLOAT [10, 50]", fillcolor=lightyellow, peripheries=1];"#,
            r#"v0 -> v1 [label="in [0, 2]"];"#,
            // battery: source electric, or (source hybrid and reserve < 200)
            r#"c0 [label="or", shape=ellipse, style=solid];"#,
            r#"v0 -> c0 [label="in [1]"];"#,
            r#"c1 [label="and", shape=ellipse, style=solid];"#,
            r#"v0 -> c1 [label="in [2]"];"#,
            r#"v1 -> c1 [label="< 200"];"#,
            "c1 -> c0;",
            "c0 -> v2;",
            "}",
        ];
        for line in expected {
            assert!(lines.contains(&line), "missing {line} in\n{dot}");
        }
    }

    #[test]
    fn test_to_dot_constraints_and_relations() {
        let mut ds = DesignSpace::named(&[
            ("m \"motors\"", XType::Int(0, 2)),
            ("e", XType::Enum(2)),
            ("l", XType::Float(1., 4.)),
        ])
        .unwrap();
        ds.forbid(0, &[2.], "e", &[1.])
            .unwrap()
            .at_least("l", 0, 1.)
            .unwrap();
        let dot = ds.to_dot();
        assert!(dot.contains(r#"label="m \"motors\"\nINT [0, 2]""#), "{dot}");
        assert!(dot.contains("fillcolor=white, peripheries=2"), "{dot}");
        assert!(
            dot.contains(r#"v0 -> v1 [dir=none, style=dashed, label="forbid [2] / [1]"];"#),
            "{dot}"
        );
        assert!(
            dot.contains(r#"v0 -> v2 [style=dotted, label=">= +1"];"#),
            "{dot}"
        );
    }
}
