import AVFoundation
import CoreImage
import SwiftUI
import Vision
import UIKit

/// Canlı kamera: ön plan (lezyon) aydınlık, arka plan koyu gösterilen
/// gerçek zamanlı segmentasyon görünümü. Sunucuya tahmin isteği throttled gider.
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
    var frameInterval: TimeInterval = 2.5
    var onFrame: ((UIImage) -> Void)?
    private let session = AVCaptureSession()
    private let videoQueue = DispatchQueue(label: "skinscan.camera.frames", qos: .userInteractive)
    private let ciContext = CIContext(options: [.cacheIntermediates: false])
    private var lastMask: CIImage?
    private var frameCounter = 0
    private var lastSent = Date.distantPast

    private let imageView: UIImageView = {
        let view = UIImageView()
        view.contentMode = .scaleAspectFill
        view.clipsToBounds = true
        return view
    }()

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
        guard session.inputs.isEmpty else { return }
        session.sessionPreset = .medium
        guard let device = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back),
              let input = try? AVCaptureDeviceInput(device: device), session.canAddInput(input) else {
            DispatchQueue.main.async { [weak self] in
                let label = UILabel()
                label.text = "Kamera açılamadı"
                label.textColor = .white
                label.translatesAutoresizingMaskIntoConstraints = false
                self?.view.addSubview(label)
                NSLayoutConstraint.activate([
                    label.centerXAnchor.constraint(equalTo: self?.view.centerXAnchor ?? NSLayoutXAxisAnchor()),
                    label.centerYAnchor.constraint(equalTo: self?.view.centerYAnchor ?? NSLayoutYAxisAnchor()),
                ])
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
        view.addSubview(imageView)
        imageView.frame = view.bounds
        imageView.autoresizingMask = [.flexibleWidth, .flexibleHeight]
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        let input = CIImage(cvPixelBuffer: pixelBuffer)

        // Maske her ~8 karede bir güncellenir; aradaki karelerde son maskenin kullanımı
        // akıcı bir segmentasyon görünümü sağlar.
        frameCounter += 1
        if frameCounter % 8 == 0 {
            lastMask = computeForegroundMask(pixelBuffer: pixelBuffer)
        }

        let dimmed = input.applyingFilter("CIColorControls", parameters: [
            kCIInputBrightnessKey: -0.5,
            kCIInputSaturationKey: 0.3,
        ])
        let whiteMask = CIImage(color: CIColor.white).cropped(to: input.extent)
        let blackMask = CIImage(color: CIColor.black).cropped(to: input.extent)
        let mask = lastMask ?? whiteMask

        // 1) Ön plan aydınlık, arka plan koyu:
        var painted = input.applyingFilter("CIBlendWithMask", parameters: [
            kCIInputBackgroundImageKey: dimmed,
            kCIInputImageKey: input,
            kCIInputMaskImageKey: mask,
        ])

        // 2) Maske bölgesini teal ile boya (Grad-CAM değil, segmentasyon dolgusu):
        let tint = CIImage(color: CIColor(red: 13 / 255, green: 148 / 255, blue: 136 / 255))
            .cropped(to: input.extent)
        let maskedTint = tint.applyingFilter("CIBlendWithMask", parameters: [
            kCIInputBackgroundImageKey: blackMask,
            kCIInputImageKey: tint,
            kCIInputMaskImageKey: mask,
        ])
        let faded = maskedTint.applyingFilter("CIColorMatrix", parameters: [
            "inputAVector": CIVector(x: 0, y: 0, z: 0, w: 0.42),
        ])
        painted = painted.applyingFilter("CISourceOverCompositing", parameters: [
            kCIInputImageKey: faded,
            kCIInputBackgroundImageKey: painted,
        ])
        guard let display = ciContext.createCGImage(painted, from: input.extent) else { return }
        let displayImage = UIImage(cgImage: display)

        // Sunucu tahmini: orijinal (karartılmamış) kare, throttle'lı gider.
        var predictionFrame: UIImage?
        if Date().timeIntervalSince(lastSent) >= frameInterval {
            lastSent = Date()
            if let original = ciContext.createCGImage(input, from: input.extent) {
                predictionFrame = downscaled(UIImage(cgImage: original), maxSide: 1024)
            }
        }

        DispatchQueue.main.async { [weak self] in
            self?.imageView.image = displayImage
            if let predictionFrame {
                self?.onFrame?(predictionFrame)
            }
        }
    }

    private func computeForegroundMask(pixelBuffer: CVPixelBuffer) -> CIImage? {
        let request = VNGenerateForegroundInstanceMaskRequest()
        let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer, orientation: .up, options: [:])
        do {
            try handler.perform([request])
            guard let observation = request.results?.first else { return nil }
            let maskBuffer = try observation.generateScaledMaskForImage(forInstances: observation.allInstances, from: handler)
            return CIImage(cvPixelBuffer: maskBuffer)
        } catch {
            return nil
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
