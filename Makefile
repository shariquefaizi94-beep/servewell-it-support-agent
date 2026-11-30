# On Windows, python3 is usually the Microsoft Store stub; use python there.
ifeq ($(OS),Windows_NT)
PY ?= python
else
PY ?= python3
endif

setup:            ## install dependencies
	$(PY) -m pip install -r requirements.txt

train:            ## build KB index + prior + escalation model on ALL labelled tickets (use before the demo / unseen test)
	$(PY) scripts/train.py

eval:             ## hold-out training, full evaluation report, then retrain on all data
	$(PY) scripts/train.py --holdout 0.2
	$(PY) scripts/evaluate.py
	$(PY) scripts/train.py

test:
	$(PY) -m pytest -q

demo:             ## narrated run of the fresh sample tickets
	$(PY) run.py ticket --file samples/new_tickets/NEW-002.json

ui:
	streamlit run app/streamlit_app.py

clean:
	rm -rf runs artifacts eval/*.png eval/results.json
