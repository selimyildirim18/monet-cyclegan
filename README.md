# Monet Style Transfer with CycleGAN

This project turns photographs into Monet style paintings with a CycleGAN generator. A Streamlit app transforms an uploaded photo and lets you download the result.

## Dataset

Kaggle I'm Something of a Painter Myself (not included).

## Results

Generative model; quality is judged visually.

Note: this is a baseline model. The training data has only 300 Monet paintings, so the style transfer is subtle; more data should bring the results closer to Monet's style.

## Run

```
pip install -r requirements.txt
streamlit run app.py
```

Live demo: https://huggingface.co/spaces/selimyildirim18/MonetCycleGAN
