import AVFoundation
import SwiftUI
import UIKit

/// Canlı kamera: görsel efekt yok (segmentasyon/Grad-CAM kapalı).
/// Düz önizleme + throttle'lı sunucu tahmin istekleri.
struct LiveCameraView: UIViewControllerRepresentable {
    var frameInterval: TimeInterval
    var onFrame: (UIImage) -> Void

    func makeUIViewController(context: Context) -> LiveCameraController {
        let controller = LiveCameraController()
        controller.frameInterval = frameInterval
        controller.onFrame = onFrame
        return controller
    }

    func updateUIViewController(_ controller: LiveCameraController, context: Context) {
        controller.frameInterval = frameInterval
        controller.onFrame = onFrame
    }
}

final class LiveCameraController: UIViewController, AVCaptureVideoDataOutputSampleBufferDelegate {
    var frameInterval: TimeInterval = 1.5
    var onFrame: ((UIImage) -> Void)?
    private let session = AVCaptureSession()
    private let previewLayer = AVCaptureVideoPreviewLayer()
    private let videoQueue = DispatchQueue(label: "skinscan.camera.frames", qos: .utility)
    private var configured = false
    private var lastSent = Date.distantPast

    override func viewDidLoad() {
        super.viewDidLoad()
        view.backgroundColor = .black
        configureIfNeeded()
    }

    override func viewWillAppear(_ animated: Bool) {
        super.viewWillAppear(animated)
        configureIfNeeded()
        videoQueue.async { [weak self] in
            guard let self, !self.session.isRunning else { return }
            self.session.startRunning()
        }
    }

    override func viewWillDisappear(_ animated: Bool) {
        super.viewWillDisappear(animated)
        videoQueue.async { [weak self] in
            guard let self, self.session.isRunning else { return }
            self.session.stopRunning()
        }
    }

    private func configureIfNeeded() {
        guard !configured else { return }
        configured = true
        session.sessionPreset = .medium
        guard let device = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back),
              let input = try? AVCaptureDeviceInput(device: device), session.canAddInput(input) else {
            DispatchQueue.main.async { [weak self] in
                let label = UILabel()
                label.text = "Kamera açılamadı"
                label.textColor = .white
                label.frame = self?.view.bounds ?? .zero
                self?.view.addSubview(label)
            }
            return
        }
        session.addInput(input)
        let output = AVCaptureVideoDataOutput()
        output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
        output.alwaysDiscardsLateVideoFrames = true
        output.setSampleBufferDelegate(self, queue: videoQueue)
        if session.canAddOutput(output) { session.addOutput(output) }
        if let connection = output.connection(with: .video),
           connection.isVideoRotationAngleSupported(90) {
            connection.videoRotationAngle = 90
        }
        previewLayer.session = session
        previewLayer.videoGravity = .resizeAspectFill
        previewLayer.frame = view.bounds
        view.layer.insertSublayer(previewLayer, at: 0)
    }

    override func viewDidLayoutSubviews() {
        super.viewDidLayoutSubviews()
        previewLayer.frame = view.bounds
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        guard Date().timeIntervalSince(lastSent) >= frameInterval,
              let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        let ciImage = CIImage(cvPixelBuffer: pixelBuffer)
        let context = CIContext(options: [.cacheIntermediates: false])
        guard let cgImage = context.createCGImage(ciImage, from: ciImage.extent) else { return }
        let full = UIImage(cgImage: cgImage)
        let frame = downscaled(full, maxSide: 1024)
        lastSent = Date()
        DispatchQueue.main.async { [weak self] in
            self?.onFrame?(frame)
        }
    }

    private func downscaled(_ image: UIImage, maxSide: CGFloat) -> UIImage {
        let largest = max(image.size.width, image.size.height)
        guard largest > maxSide, largest > 0 else { return image }
        let scale = maxSide / largest
        let size = CGSize(width: image.size.width * scale, height: image.size.height * scale)
        let renderer = UIGraphicsImageRenderer(size: size)
        return renderer.image { _ in image.draw(in: CGRect(origin: .zero, size: size)) }
    }
}
