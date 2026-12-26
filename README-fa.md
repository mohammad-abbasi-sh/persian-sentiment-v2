# تحلیل احساسات فارسی — نسخه ۲

[English README](README.md)

طبقه‌بندی دودویی احساسات نظرات فارسی — بازسازی تمیز پروژه
[persian-sentiment-analysis](https://github.com/mohammad-abbasi-sh/persian-sentiment-analysis)
که با شبکه Bidirectional LSTM روی بیش از ۲۳٬۰۰۰ نظر دیجی‌کالا به دقت
تست ۸۹ تا ۹۰ درصد رسید (این عدد نتیجه نسخه ۱ روی داده نسخه ۱ است).

نسخه ۱ یک اسکریپت کولب بود: اتصال به درایو، جادوهای نوت‌بوک، آموزش و
پیش‌بینی درهم‌تنیده، بدون تست. نسخه ۲ همان معماری را نگه می‌دارد و
مهندسی‌اش را درست می‌کند:

- پکیج قابل ایمپورت + `train.py` و `predict.py` جدا
- **بدون هیچ وابستگی** اجرا می‌شود: خط مبنای Naive Bayes با کتابخانه
  استاندارد پایتون؛ تنسورفلو فقط برای مسیر BiLSTM لازم است
- نرمال‌سازی فارسی قطعی و تست‌شده: ی/ک عربی به فارسی، ارقام، حفظ
  نیم‌فاصله داخل توکن («نمی‌شود» یک توکن می‌ماند)
- علامت‌گذاری نفی: «خوب نیست» با «خوب» یکی دیده نمی‌شود
- ۲۴ تست واحد + CI روی گیت‌هاب اکشنز

## شروع سریع

```bash
git clone https://github.com/mohammad-abbasi-sh/persian-sentiment-v2.git
cd persian-sentiment-v2

python3 train.py --csv examples/sample_reviews.csv --out model.json --eval
python3 predict.py --model model.json "این گوشی فوق‌العاده است و خیلی راضی‌ام"
python3 predict.py --model model.json "کیفیتش خوب نیست و از خریدم پشیمونم"
```

## عددهای دمو — و معنای واقعی‌شان

خروجی واقعی روی نمونه همراه پروژه (متن کامل:
[`examples/demo_output.txt`](examples/demo_output.txt)):

```text
loaded 264 rows (positive=132, negative=132, skipped=0)
held-out split: train=198 test=66 (seed=42)
accuracy   0.8636  (n=66)
```

این نمونه **داده مصنوعی نمایشی** است (۲۰۰ ردیف قالبی از جنبه‌ها و
گزاره‌های نوشته‌شده برای همین ریپو + ۶۴ نظر دست‌نویس؛ جزئیات در
[`examples/README.md`](examples/README.md)). دیتاست دیجی‌کالای نسخه ۱
اینجا بازنشر نشده است. پس ۸۶٫۳۶ درصد فقط ثابت می‌کند پایپلاین درست
آموزش می‌بیند، ارزیابی می‌کند و پیش‌بینی می‌کند؛ ادعای دقت واقعی
نیست و با ۸۹ تا ۹۰ درصد نسخه ۱ قابل مقایسه نیست. برای عدد واقعی،
CSV خودتان را با ستون‌های `text,label` بدهید — تقسیم داده طبقه‌ای و
قطعی است و عددتان قابل بازتولید خواهد بود.

## مسیر BiLSTM (معماری نسخه ۱)

```bash
pip install -r requirements-bilstm.txt
python3 train.py --csv your_reviews.csv --bilstm --out-dir artifacts/
```

```text
Embedding(100) → Bidirectional LSTM(32) → GlobalMaxPooling
               → Dense(20, ReLU) → Dropout(0.3) → Softmax(2)
```

## تست‌ها

```bash
python3 -m unittest discover -s tests -v
# Ran 24 tests ... OK
```

## مجوز

MIT — فایل [LICENSE](LICENSE) را ببینید.

---

*هفته ۱۰ از برنامه «۱۲ هفته، ۱۲ پروژه» — هر شنبه یک پروژه واقعی
SEO × AI.*
