@echo off
setlocal

echo Step 1: Building metadata CSV...
python dataset_builder.py --input_dir dataset/frames --output_csv dataset/metadata.csv
if errorlevel 1 goto :error

echo Step 2: Training model...
python train.py --csv dataset/metadata.csv --epochs 5 --batch_size 4
if errorlevel 1 goto :error

echo Step 3: Starting Streamlit...
python -m streamlit run app.py
if errorlevel 1 goto :error

goto :end

:error
echo.
echo An error occurred. Check the messages above.
pause
exit /b 1

:end
endlocal
