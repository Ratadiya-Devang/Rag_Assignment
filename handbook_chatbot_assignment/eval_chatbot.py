import pandas as pd
from pdf_chatbot import answer_question

QUESTIONS_CSV = "chatbot_questions.csv"
OUTPUTS_CSV = "chatbot_outputs.csv"
REFUSAL_PHRASE = "not in the handbook"


def evaluate():
    df = pd.read_csv(QUESTIONS_CSV)
    rows = []

    ans_total = ans_correct = 0
    unans_total = unans_correct = 0

    for _, row in df.iterrows():
        q = str(row["question"])
        answerable = bool(row["answerable"])
        expected_kw = str(row["expected_keyword"]) if pd.notna(row["expected_keyword"]) else ""

        answer, pages = answer_question(q)
        ans_lower = answer.strip().lower()

        if answerable:
            is_correct = expected_kw.lower() in ans_lower
            ans_total += 1
            ans_correct += int(is_correct)
        else:
            is_correct = REFUSAL_PHRASE in ans_lower
            unans_total += 1
            unans_correct += int(is_correct)

        rows.append({
            "id": row["id"],
            "question": q,
            "answerable": answerable,
            "expected_keyword": expected_kw,
            "answer": answer,
            "source_pages": ",".join(str(p) for p in pages),
            "correct": is_correct,
        })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUTPUTS_CSV, index=False)

    print(f"Saved results to {OUTPUTS_CSV}")
    print(f"Answerable score:   {ans_correct} / {ans_total}")
    print(f"Unanswerable score: {unans_correct} / {unans_total}")
    print(f"Overall score:      {ans_correct + unans_correct} / {ans_total + unans_total}")


if __name__ == "__main__":
    evaluate()
