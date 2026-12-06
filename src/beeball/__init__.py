"""beeball: heat balance of the defensive honeybee ball (bee-balling) around a hornet.

Modules
-------
params   physical parameters and their sources
sphere   eigenfunction series and finite-volume solver for the conducting sphere
lumped   well-mixed ball models: fixed power, proportional and saturated thermostats
hornet   lumped hornet driven by its environment, with optional own heat production
fitting  multi-start least squares, AIC/BIC, standard errors
data     loaders for the digitised data
"""
__version__ = "2.0.0"
