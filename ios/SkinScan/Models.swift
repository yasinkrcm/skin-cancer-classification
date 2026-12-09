import Foundation
import UIKit

struct ClassScore: Codable, Identifiable {
    let code: String
    let name: String
    let risk: String
    let score: Double
    var id: String { code }
}

struct AnalysisResponse: Codable {
    let model: String
    let prediction: ClassScore
    let scores: [ClassScore]
    let target: String?
    let heatmapPng: String?
    let overlayPng: String?
    let originalPng: String?
    let disclaimer: String

    enum CodingKeys: String, CodingKey {
        case model, prediction, scores, target, disclaimer
        case heatmapPng = "heatmap_png"
        case overlayPng = "overlay_png"
        case originalPng = "original_png"
    }

    static func image(_ b64: String?) -> UIImage? {
        guard let b64, let data = Data(base64Encoded: b64) else { return nil }
        return UIImage(data: data)
    }
}
