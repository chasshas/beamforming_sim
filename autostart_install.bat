@echo off
rem Windows 로그인 시 전시 모드가 자동으로 시작되도록 등록
chcp 65001 >nul
set "STARTUP=%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup"
> "%STARTUP%\beamforming_exhibit.bat" (
    echo @echo off
    echo timeout /t 15 /nobreak ^>nul
    echo start "" /min "%~dp0run_exhibit.bat"
)
echo 등록 완료: 다음 로그인부터 15초 뒤 전시 모드가 자동 실행됩니다.
echo 해제하려면 autostart_remove.bat 을 실행하세요.
pause
