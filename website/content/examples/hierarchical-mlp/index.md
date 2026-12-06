+++
title = "MLP tuning"
weight = 30
+++

# Hierarchical design space: [MLP tuning](https://github.com/relf/EGObox/blob/master/python/examples/hierarchical_mlp.py)

Some hyperparameters only exist for some values of others, see [DesignSpace](@/python-api.md#designspace)
and the [hierarchical tutorial](@/tutorials.md).

**About this example.** The design space is the MLP of Saves et al. (2026),
[Modeling hierarchical spaces: a review and unified framework for surrogate-based architecture design](https://doi.org/10.1007/s00158-026-04249-2),
Table 1 with the value constraints of Fig. 14. The first two printed lines reproduce the paper's Table 6:
2250 declared configurations, 207 valid (imputation ratio 10.87), and 4 of the 7 continuous variables included
on average (imputation ratio 1.75). The paper reports no optimization result on the MLP: its objective is the
accuracy of the trained network (Audet et al. 2023). Here the loss is an analytic stand-in with a known optimum
(Adam, 2 layers of 45 units, Sigmoid and a learning rate of 0.2), which `Egor` finds while only evaluating valid points.

```python
{{ < include_code 
    url="https://raw.githubusercontent.com/relf/EGObox/master/python/examples/hierarchical_mlp.py" 
    lang="python" /> 
}}
```

```bash
2250 declared configurations, 207 valid (imputation ratio 10.87)
7 continuous variables, 4.0 included on average (imputation ratio 1.75)
Minimum loss 0.0003 at
       learning_rate: 0.2
          activation: 1
           optimizer: 1
               decay: 0 (excluded)
        power_update: 0 (excluded)
       average_start: 0 (excluded)
   running_average_1: 0.888
   running_average_2: 0.89
 numerical_stability: 0.104
              layers: 2
             units_1: 45
             units_2: 45
             units_3: 25 (excluded)
```

![Hierarchical MLP optimization convergence](hierarchical_mlp.png)
