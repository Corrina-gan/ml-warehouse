"""Comparison and refinement of the warehouse learners.

selection.py reads the official 100,000-step runs and shortlists from
those files. ensemble.py scores a majority vote of the saved greedy
policies on the same held-out seeds. tune.py searches each algorithm's
own settings on a separate seed range.

bootstrap.py resamples 100 episode delivery counts into a 95% interval.
behaviour.py records which robot and which shelf region delivered, and
how long a new request waits. conditions.py transfers the tuned tiny
policies onto the other registered layouts and retrains the tables with
the tuned settings. auto_refine.py starts from those settings, then
scores and adjusts for at most three rounds.
None of these modules changes the tiny comparison runs.
"""
