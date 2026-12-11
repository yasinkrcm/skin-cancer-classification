import Foundation
import UIKit

enum APIError: LocalizedError {
    case badURL, server(String)
    var errorDescription: String? {
        switch self {
        case .badURL: return "Sunucu adresi geçersiz."
        case .server(let m): return m
        }
    }
}

struct APIClient {
    var baseURL: String
    var apiKey: String = ""

    private func request(path: String, query: [URLQueryItem] = [], image: UIImage) async throws -> Data {
        guard var comps = URLComponents(string: baseURL.trimmingCharacters(in: .whitespaces) + path) else { throw APIError.badURL }
        if !query.isEmpty { comps.queryItems = query }
        guard let url = comps.url, let jpeg = image.jpegData(compressionQuality: 0.9) else { throw APIError.badURL }
        let boundary = "Boundary-\(UUID().uuidString)"
        var req = URLRequest(url: url, timeoutInterval: 60)
        req.httpMethod = "POST"
        req.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")
        if !apiKey.isEmpty { req.setValue(apiKey, forHTTPHeaderField: "X-API-Key") }
        var body = Data()
        body.append("--\(boundary)\r\nContent-Disposition: form-data; name=\"file\"; filename=\"lesion.jpg\"\r\nContent-Type: image/jpeg\r\n\r\n".data(using: .utf8)!)
        body.append(jpeg)
        body.append("\r\n--\(boundary)--\r\n".data(using: .utf8)!)
        req.httpBody = body
        let (data, resp) = try await URLSession.shared.data(for: req)
        if let http = resp as? HTTPURLResponse, http.statusCode != 200 {
            throw APIError.server("Sunucu hatası (\(http.statusCode)): " + (String(data: data, encoding: .utf8) ?? ""))
        }
        return data
    }

    func predict(_ image: UIImage, model: String) async throws -> AnalysisResponse {
        let q = [URLQueryItem(name: "model", value: model)]
        return try JSONDecoder().decode(AnalysisResponse.self, from: try await request(path: "/predict", query: q, image: image))
    }

    func gradcam(_ image: UIImage, model: String, target: String?) async throws -> AnalysisResponse {
        var q = [URLQueryItem(name: "model", value: model)]
        if let target { q.append(URLQueryItem(name: "target", value: target)) }
        return try JSONDecoder().decode(AnalysisResponse.self, from: try await request(path: "/gradcam", query: q, image: image))
    }
}
