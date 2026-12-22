"""Plain library behind the searchrl environment. It does not import OpenEnv.

Modules:
    dsl      parse and compile learner programs
    ops      the operations a program may call
    interp   run a compiled program over a batch of streams
    tasks    non-stationary stream generators
    baseline the NN+GD seed program and its tuning sweep
    score    prequential and paired scoring
    episode  budgets, caching and the visible and hidden pools
"""
