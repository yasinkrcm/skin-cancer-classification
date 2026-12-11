import SwiftUI
import PhotosUI

struct ContentView: View {
    @AppStorage("serverURL") private var serverURL = "http://172.20.10.2:8000"
    @AppStorage("apiKey") private var apiKey = ""
    @AppStorage("model") private var model = "densenet121"
    @State private var pickerItem: PhotosPickerItem?
    @State private var image: UIImage?
    @State private var result: AnalysisResponse?
    @State private var target: String = ""
    @State private var view = 2           // 0 orijinal, 1 ısı haritası, 2 bindirme
    @State private var loading = false
    @State private var error: String?
    @State private var showCamera = false
    @State private var showLive = false
    @State private var showSettings = false

    private var client: APIClient { APIClient(baseURL: serverURL, apiKey: apiKey) }

    private static let modelOptions: [(code: String, label: String)] = [
        ("densenet121", "DenseNet 121"),
        ("densenet169", "DenseNet 169"),
        ("densenet201", "DenseNet 201"),
    ]

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(spacing: 16) {
                    Picker("Model", selection: $model) {
                        ForEach(Self.modelOptions, id: \.code) { Text($0.label).tag($0.code) }
                    }
                    .pickerStyle(.segmented)
                    .onChange(of: model) { _, _ in result = nil; target = "" }
                    preview
                    HStack {
                        PhotosPicker(selection: $pickerItem, matching: .images) { Label("Galeri", systemImage: "photo") }
                            .buttonStyle(.bordered)
                        if UIImagePickerController.isSourceTypeAvailable(.camera) {
                            Button { showCamera = true } label: { Label("Kamera", systemImage: "camera") }
                                .buttonStyle(.bordered)
                        }
                    }
                    if image != nil {
                        HStack {
                            Button("Tahmin yap") { run(cam: false) }.buttonStyle(.borderedProminent)
                            Button("Grad-CAM") { run(cam: true) }.buttonStyle(.borderedProminent).tint(.teal)
                        }
                        .disabled(loading)
                    }
                    if UIImagePickerController.isSourceTypeAvailable(.camera) {
                        Button {
                            result = nil; target = ""
                            showLive = true
                        } label: {
                            Label("Canlı analiz", systemImage: "video.fill")
                        }
                        .buttonStyle(.bordered)
                        .tint(.mint)
                    }
                    if loading { ProgressView("Analiz ediliyor…") }
                    if let error { Text(error).foregroundStyle(.red).font(.footnote) }
                    if let r = result { resultCard(r) }
                }
                .padding()
            }
            .navigationTitle("Cilt Analizi")
            .toolbar { Button { showSettings = true } label: { Image(systemName: "gearshape") } }
            .sheet(isPresented: $showSettings) { settings }
            .sheet(isPresented: $showCamera) { CameraPicker { image = $0; result = nil } }
            .fullScreenCover(isPresented: $showLive) {
                liveSheet
                    .ignoresSafeArea()
            }
            .onChange(of: pickerItem) { _, item in
                Task {
                    if let data = try? await item?.loadTransferable(type: Data.self), let ui = UIImage(data: data) {
                        image = ui; result = nil; error = nil
                    }
                }
            }
            .preferredColorScheme(.dark)
            .tint(Color(red: 20 / 255, green: 184 / 255, blue: 166 / 255))
        }
    }

    @ViewBuilder private var preview: some View {
        let shown: UIImage? = {
            guard let r = result, view > 0, let cam = (view == 1 ? AnalysisResponse.image(r.heatmapPng) : AnalysisResponse.image(r.overlayPng)) else { return image }
            return cam
        }()
        if let shown {
            Image(uiImage: shown).resizable().scaledToFit().frame(maxHeight: 320).clipShape(RoundedRectangle(cornerRadius: 12))
            if result?.heatmapPng != nil {
                Picker("Görünüm", selection: $view) {
                    Text("Orijinal").tag(0); Text("Isı haritası").tag(1); Text("Bindirme").tag(2)
                }.pickerStyle(.segmented)
            }
        } else {
            RoundedRectangle(cornerRadius: 12).fill(.gray.opacity(0.15)).frame(height: 240)
                .overlay(Text("Bir cilt lezyonu fotoğrafı seçin").foregroundStyle(.secondary))
        }
    }

    private func resultCard(_ r: AnalysisResponse) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            Text(r.prediction.name).font(.title3.bold())
            Text("%\(Int((r.prediction.score * 100).rounded())) · \(r.prediction.risk) · model: \(r.model)").font(.subheadline).foregroundStyle(.secondary)
            ForEach(r.scores) { s in
                VStack(alignment: .leading, spacing: 2) {
                    HStack { Text(s.name).font(.caption); Spacer(); Text(String(format: "%%%.1f", s.score * 100)).font(.caption) }
                    ProgressView(value: s.score).tint(s.code == r.prediction.code ? .teal : .gray)
                }
            }
            Picker("Grad-CAM hedefi", selection: $target) {
                Text("Tahmin edilen sınıf").tag("")
                ForEach(r.scores) { Text($0.name).tag($0.code) }
            }
            Text(r.disclaimer).font(.caption2).foregroundStyle(.secondary)
        }
        .padding().background(.thinMaterial, in: RoundedRectangle(cornerRadius: 12))
    }

    private var liveSheet: some View {
        ZStack(alignment: .bottom) {
            LiveCameraView(frameInterval: 1.5) { frame in
                runLive(frame)
            }
            .background(Color.black)
            VStack(spacing: 10) {
                HStack {
                    if loading {
                        HStack(spacing: 8) {
                            ProgressView().tint(.white)
                            Text("Analiz ediliyor…").font(.footnote).foregroundStyle(.white)
                        }
                        .padding(10)
                        .background(.black.opacity(0.55), in: RoundedRectangle(cornerRadius: 10))
                    }
                    if let error {
                        Text(error).font(.footnote).foregroundStyle(.red)
                            .padding(8)
                            .background(.black.opacity(0.55), in: RoundedRectangle(cornerRadius: 10))
                    }
                    Spacer()
                    Button { showLive = false } label: {
                        Image(systemName: "xmark.circle.fill")
                            .font(.title2)
                            .foregroundStyle(.white.opacity(0.85))
                    }
                }
                if let r = result {
                    let second = r.scores.filter { $0.code != r.prediction.code }.max { $0.score < $1.score }
                    VStack(alignment: .leading, spacing: 6) {
                        HStack(spacing: 9) {
                            Text(r.prediction.name).font(.title3.bold()).foregroundStyle(.white)
                            Text(r.prediction.code)
                                .font(.caption2.weight(.bold))
                                .foregroundStyle(Color(red: 20 / 255, green: 184 / 255, blue: 166 / 255))
                                .padding(.horizontal, 7)
                                .padding(.vertical, 3)
                                .background(Color.teal.opacity(0.22), in: RoundedRectangle(cornerRadius: 6))
                        }
                        Text("%\(Int((r.prediction.score * 100).rounded())) · \(r.prediction.risk) · model: \(r.model)")
                            .font(.footnote).foregroundStyle(.white.opacity(0.8))
                        if let second {
                            Text("2. tahmin: \(second.name) · %\(Int((second.score * 100).rounded())) · \(second.code)")
                                .font(.caption).foregroundStyle(.white.opacity(0.65))
                        }
                    }
                    .padding(14)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(.black.opacity(0.7), in: RoundedRectangle(cornerRadius: 14))
                } else {
                    Text("Lezyonu kameraya tutun — istekler arka arkaya gider, sonuç anında güncellenir")
                        .font(.footnote).foregroundStyle(.white.opacity(0.85))
                        .padding(10)
                        .frame(maxWidth: .infinity)
                        .background(.black.opacity(0.55), in: RoundedRectangle(cornerRadius: 12))
                }
            }
            .padding(16)
        }
    }

    private func runLive(_ frame: UIImage) {
        guard !loading else { return }
        loading = true
        Task {
            defer { loading = false }
            do {
                result = try await client.gradcam(frame, model: model, target: nil)
                error = nil
            } catch {
                self.error = error.localizedDescription
            }
        }
    }

    private var settings: some View {
        NavigationStack {
            Form {
                Section("Sunucu (FastAPI)") {
                    TextField("http://IP:8000", text: $serverURL).textInputAutocapitalization(.never).keyboardType(.URL).autocorrectionDisabled()
                    SecureField("API anahtarı (varsa)", text: $apiKey)
                }
            }
            .navigationTitle("Ayarlar").toolbar { Button("Bitti") { showSettings = false } }
        }
    }

    private func run(cam: Bool) {
        guard let image else { return }
        loading = true; error = nil
        Task {
            do {
                result = cam ? try await client.gradcam(image, model: model, target: target.isEmpty ? nil : target)
                             : try await client.predict(image, model: model)
                view = cam ? 2 : 0
            } catch { self.error = error.localizedDescription }
            loading = false
        }
    }
}

struct CameraPicker: UIViewControllerRepresentable {
    var onImage: (UIImage) -> Void
    @Environment(\.dismiss) private var dismiss
    func makeUIViewController(context: Context) -> UIImagePickerController {
        let p = UIImagePickerController(); p.sourceType = .camera; p.delegate = context.coordinator; return p
    }
    func updateUIViewController(_ vc: UIImagePickerController, context: Context) {}
    func makeCoordinator() -> Coordinator { Coordinator(self) }
    final class Coordinator: NSObject, UIImagePickerControllerDelegate, UINavigationControllerDelegate {
        let parent: CameraPicker
        init(_ p: CameraPicker) { parent = p }
        func imagePickerController(_ picker: UIImagePickerController, didFinishPickingMediaWithInfo info: [UIImagePickerController.InfoKey: Any]) {
            if let img = info[.originalImage] as? UIImage { parent.onImage(img) }
            parent.dismiss()
        }
        func imagePickerControllerDidCancel(_ picker: UIImagePickerController) { parent.dismiss() }
    }
}
