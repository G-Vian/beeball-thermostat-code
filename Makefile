PY ?= python3
S := scripts

.PHONY: all analysis figures numbers clean

all: analysis figures numbers

analysis:
	$(PY) $(S)/05_heat_transfer_coefficient.py
	$(PY) $(S)/10_verify.py
	$(PY) $(S)/20_fit_ball.py
	$(PY) $(S)/25_regulation_schemes.py
	$(PY) $(S)/22_model_checks.py
	$(PY) $(S)/26_two_mode.py
	$(PY) $(S)/30_fit_hornet.py
	$(PY) $(S)/40_thermostat_section.py

figures:
	$(PY) $(S)/50_figures.py
	$(PY) $(S)/55_graphical_abstract_data.py

numbers:
	$(PY) $(S)/60_numbers_tex.py
	$(PY) $(S)/61_tables_tex.py

# removes everything the pipeline wrote
clean:
	rm -rf results figures tex
