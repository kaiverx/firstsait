from flask import Flask, render_template, request
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM

sentiment_analyzer = pipeline("sentiment-analysis", model="blanchefort/rubert-base-cased-sentiment")

tokenizer = AutoTokenizer.from_pretrained(
    "sberbank-ai/rugpt3medium_based_on_gpt2"
    )
model = AutoModelForCausalLM.from_pretrained(
    "sberbank-ai/rugpt3medium_based_on_gpt2"
)

app = Flask(__name__)


def generate_recommendation(mood):
    promt = f"Посоветуй один фильм для человека,\
        у которого настроение {mood}. Посоветуй один фильм \
        и кратко обьясни почему"
    inputs = tokenizer(promt, return_tensors="pt")
    output = model.generate(
        **inputs,
        max_length=70,
        do_sample=True,
        top_p=0.9,
        temperature=0.9,
    )

    text = tokenizer.decode(output[0], skip_special_tokens=True)
    return text[len(promt):].strip()


@app.route('/', methods=['GET', 'POST'])
def index():
    recommendation = ""
    user_text = ""

    if request.method == "POST":
        user_text = request.form.get("message", "").strip()
        if not user_text:
            recommendation = "Ты ничего не ввёл!"
        else:
            result = sentiment_analyzer(user_text)[0]
            label = result["label"]

            if label == "POSITIVE":
                recommendation = "Позитивное настроение!"
            elif label == "NEGATIVE":
                recommendation = "Негативное настроение."
            else:
                recommendation = "Нейтральное настроение."
            ai_text = generate_recommendation(recommendation)
            ai_result = f"Настроение {recommendation}, \
                            рекомендации:{ai_text}"

    return render_template('rec.html',
                           recommendation=recommendation, 
                           user_text=user_text,
                           ai_result=ai_result,
                           )

if __name__ == '__main__':
    app.run(debug=True)

