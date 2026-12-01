+++
title = "Examples"
weight = 20
+++

# Examples

The Python snippets below are included directly from source files under [`python/examples`](https://github.com/relf/EGObox/tree/master/python/examples/).
Here you can just copy-paste the code to run it locally, or click on the links to open the source files in a new tab.

## Optimization with _Egor_

### Unconstrained optimization: [Rastrigin](https://github.com/relf/EGObox/blob/master/python/examples/rastrigin.py)

```python
{{ < include_code 
    url="https://raw.githubusercontent.com/relf/EGObox/master/python/examples/rastrigin.py" 
    lang="python" /> 
}}
```

```bash
Using infill strategy: InfillStrategy.LOG_EI

===== Optimization Result =====
Best value (y*): [0.00348963]
Best point (x*): [ 0.00415341 -0.00058284]
```

![Rastrigin function optimization](img/rastrigin.png)

### Constrained optimization: [G24](https://github.com/relf/EGObox/blob/master/python/examples/g24.py)

```python
{{ < include_code 
    url="https://raw.githubusercontent.com/relf/EGObox/master/python/examples/g24.py" 
    lang="python" /> 
}}
```

```bash
Optimization f=[-5.50853583e+00  8.65985077e-04  3.83913510e-04] at [2.32948272 3.17905311]
```

### Hierarchical design space: [MLP tuning](https://github.com/relf/EGObox/blob/master/python/examples/hierarchical_mlp.py)

Some hyperparameters only exist for some values of others, see [DesignSpace](../python-api#designspace)
and the [hierarchical tutorial](../tutorials).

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

![Hierarchical MLP optimization convergence](img/hierarchical_mlp.png)

## Multi-objective optimization with _Belfegor_

### Pareto front approximation: [ZDT1](https://github.com/relf/EGObox/blob/master/python/examples/zdt1.py)

_Belfegor_ is experimental, see [Belfegor](../python-api#belfegor-multi-objective-experimental) for its options.

```python
{{ < include_code 
    url="https://raw.githubusercontent.com/relf/EGObox/master/python/examples/zdt1.py" 
    lang="python" /> 
}}
```

```bash
Pareto front of 15 points among 40 evaluations
Compromise point f=[0.26912237 0.48122994] at x=[0.26912237 0.        ]
Status ExitStatus.MAX_ITERS_REACHED in 0.323s
```

![ZDT1 Pareto front approximation](img/zdt1.png)

## Surrogate modeling with _Gpx_

### Simple surrogate model: [Kriging](https://github.com/relf/EGObox/blob/master/python/examples/kriging.py)

```python
{{ < include_code 
    url="https://raw.githubusercontent.com/relf/EGObox/master/python/examples/kriging.py" 
    lang="python" /> 
}}
```

![Gpx surrogate model](img/kriging.png) 