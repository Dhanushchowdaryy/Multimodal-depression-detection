@echo off
echo Copying model results to React app...
xcopy /Y /E "..\results_FINAL" "public\results_FINAL\"
echo Done! Results copied successfully.
echo.
echo To run the app:
echo   npm start
echo.
pause
