# AI Estate Android app

This Capacitor project packages the existing Streamlit service in an Android
WebView. For USB testing, the phone connects through ADB port forwarding to the
Streamlit server running on the development computer.

## Prepare Android

Install Android Studio with the Android SDK, SDK Platform Tools, and a supported
JDK. Then, from this directory, run:

```powershell
npm install
npm run android:sync
npm run android:open
```

Start the Streamlit app on the development computer, enable **Developer
options** and **USB debugging** on the phone, connect it, and accept the
authorization prompt. Then run these commands from this directory:

```powershell
adb devices -l
adb reverse tcp:8501 tcp:8501
cd android
.\gradlew.bat installDebug
```

`adb devices -l` should show the device as `device` before installation. Keep
the Streamlit server running and the USB forwarding active while testing.

## Standalone deployment

The mobile wrapper currently targets `http://localhost:8501`, forwarded from the
development computer. For a standalone release, deploy the Python service to a
stable HTTPS host and update the iframe URL, Capacitor navigation allowlist, and
Android network policy before building a release APK.

This is a WebView wrapper, not a native rewrite of the Streamlit interface. The
backend must remain available. Camera and location requests are declared in the
Android manifest and passed through to the embedded page; the phone may still
prompt for permission.
