# Put the project online (free) – PythonAnywhere

Result: a public link such as `https://yourname.pythonanywhere.com` that anyone can open on a laptop or a phone.
Time: about 15 minutes.

## 1. Make a zip of the project (on your laptop)

1. Open the `Fraud-Detection` folder in File Explorer.
2. Select everything **except** the `venv` folder (it is large and not needed).
3. Right-click → **Send to → Compressed (zipped) folder**. Name it `Fraud-Detection.zip`.

## 2. Create a free account

1. Go to https://www.pythonanywhere.com and choose **Pricing & signup → Create a Beginner account** (free).
2. Your username becomes your website address: `https://<username>.pythonanywhere.com`.

## 3. Upload and unzip

1. Open the **Files** tab → **Upload a file** → choose `Fraud-Detection.zip`.
2. Open the **Consoles** tab → **Bash**. Run:

```bash
mkdir -p ~/Fraud-Detection
cd ~/Fraud-Detection
unzip -o ~/Fraud-Detection.zip
ls
```

You should see `app.py`, `behaviour.py`, `templates`, `static`, `data`, `models`.

3. Install the libraries (most are already there; this makes sure):

```bash
pip3.10 install --user flask numpy joblib scikit-learn
```

## 4. Create the web app

1. Open the **Web** tab → **Add a new web app** → **Next**.
2. Choose **Manual configuration** (not "Flask") → **Python 3.10** → **Next**.
3. On the web app page:
   - **Source code:** `/home/<username>/Fraud-Detection`
   - **Working directory:** `/home/<username>/Fraud-Detection`
4. Click the **WSGI configuration file** link. Delete everything in it and paste (replace `<username>`):

```python
import sys
path = "/home/<username>/Fraud-Detection"
if path not in sys.path:
    sys.path.insert(0, path)
from app import app as application
```

   Click **Save**.
5. Back on the Web tab, under **Static files**, add:
   - URL: `/static/`
   - Directory: `/home/<username>/Fraud-Detection/static`
6. Click the green **Reload** button at the top.

## 5. Open it

- Enrollment: `https://<username>.pythonanywhere.com/`
- Bank login: `https://<username>.pythonanywhere.com/login`
- Dashboard: `https://<username>.pythonanywhere.com/dashboard`

Open the enrollment page on your **phone** and record 3 touch patterns – then the phone login uses touch dynamics.

## If something goes wrong

- Web tab → **Error log** (bottom of the page) shows the exact error.
- After changing any file: Web tab → **Reload**.
- Free accounts must click "Run until 3 months from today" on the Web tab every 3 months to keep the site on.

Note: the website is a demonstration with a fictional bank. Use demo passwords only.
