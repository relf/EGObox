+++
title = "MLP tuning"
weight = 30
+++

# Hierarchical design space: [MLP tuning](https://github.com/relf/EGObox/blob/master/python/examples/hierarchical_mlp.py)

Some hyperparameters only exist for some values of others, see [DesignSpace](@/python-api.md#designspace)
and the [hierarchical tutorial](@/tutorials.md).

```python
{{ < include_code 
    url="https://raw.githubusercontent.com/relf/EGObox/master/python/examples/hierarchical_mlp.py" 
    lang="python" /> 
}}
```

```bash
2250 declared configurations, 207 valid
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
