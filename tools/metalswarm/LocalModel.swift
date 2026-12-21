// The OS on-device model only. No networking, tools, plug-ins or account APIs.
import Foundation
import FoundationModels

struct Answer: Encodable {
    let availability: String
    var text: String?
    var inputTokens: Int?
    var outputTokens: Int?
}

func emit(_ answer: Answer) throws {
    let data = try JSONEncoder().encode(answer)
    FileHandle.standardOutput.write(data)
    FileHandle.standardOutput.write(Data([10]))
}

@main
struct LocalModel {
    static func main() async {
        do { try await run() }
        catch {
            let error = error as NSError
            try? emit(Answer(availability: "generation failed (\(error.domain), \(error.code))"))
            exit(1)
        }
    }
    static func run() async throws {
        guard #available(macOS 26.0, *) else {
            try emit(Answer(availability: "requires macOS 26"))
            return
        }
        let model = SystemLanguageModel.default
        guard case .available = model.availability else {
            try emit(Answer(availability: String(describing: model.availability)))
            return
        }
        var answer = Answer(availability: "available")
        if CommandLine.arguments.count == 2 && CommandLine.arguments[1] == "generate" {
            let data = FileHandle.standardInput.readDataToEndOfFile()
            guard data.count <= 12288, let prompt = String(data: data, encoding: .utf8) else {
                throw CocoaError(.fileReadCorruptFile)
            }
            let session = LanguageModelSession(model: model, tools: [])
            let options = GenerationOptions(temperature: 0.4, maximumResponseTokens: 512)
            let text = try await session.respond(to: prompt, options: options).content
            answer.text = text
            if #available(macOS 26.4, *) {
                answer.inputTokens = try await model.tokenCount(for: prompt)
                answer.outputTokens = try await model.tokenCount(for: text)
            }
        }
        try emit(answer)
    }
}
