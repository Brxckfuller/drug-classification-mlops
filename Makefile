install:
	pip install -r requirements.txt

train:
	python src/train.py

evaluate:
	python src/evaluate.py

test:
	PYTHONPATH=. pytest

run:
	streamlit run app/streamlit_app.py