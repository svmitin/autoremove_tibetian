if not exist "venv"(
    python -m venv venv
    source venv/bin/activate.bat
    pip3 install -r requirements.txt
) else (
    source venv/bin/activate.bat
)
python app.py
