# iOS uygulaması (SwiftUI, iOS 17+)

Mac'te Xcode gerekir. Bu dosyalar derlenmeden yazıldı; ilk derlemede küçük düzeltme gerekirse Xcode hatayı gösterir.

1. Xcode → **File ▸ New ▸ Project ▸ iOS App** (Interface: SwiftUI, Language: Swift, ad: `SkinScan`).
2. Otomatik oluşan `SkinScanApp.swift` ve `ContentView.swift` dosyalarını silin; `ios/SkinScan/` içindeki 4 dosyayı projeye sürükleyin (Copy items if needed).
3. Target ▸ **Info** sekmesine ekleyin:
   - `Privacy - Camera Usage Description` = "Lezyon fotoğrafı çekmek için"
   - `App Transport Security Settings ▸ Allow Local Networking` = YES (http://yerel-ip için)
4. Mac'te backend'i başlatın (`README.md` bölüm 8). iPhone ve Mac aynı Wi-Fi'de olmalı.
   Mac IP'si: `ipconfig getifaddr en0`. Uygulamada ⚙︎ ▸ `http://<IP>:8000`.
5. Simülatörde kamera yoktur; galeriyi kullanın. Gerçek cihazda Signing ▸ Team seçin.
