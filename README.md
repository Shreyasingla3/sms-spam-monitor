# Live SMS Spam Detection

Message source -> Queue -> Filter -> Clean + model -> 10 s windows -> Dashboard

    streamlit_app.py      frontend
    backend/textprep.py   cleaning (used by training and live)
    backend/train.py      data, split, model, scores
    backend/pipeline.py   producer, queue, consumer, windows

Run: `pip install -r requirements.txt` then `streamlit run streamlit_app.py`
