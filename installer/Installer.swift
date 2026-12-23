// The small ThunderTalk installer: one window that downloads the current release, checks
// that it is ours and intact, puts it into Applications and opens it.
//
// Sources are those of the app's own updater (core/netsource.py): in mainland China
// ModelScope, then Cloudflare R2, then GitHub; elsewhere GitHub, R2, ModelScope. Whatever
// serves the file, it is installed only if its sha256 matches the manifest AND it is
// notarized by Apple and signed by our Developer ID team.
//
// Build: build_macos.py make_installer(). Headless check: --install-to <folder> [--lang zh].

import AppKit
import CryptoKit
import Security
import SwiftUI

let bundleID = "com.thundertalk.app"
let teamID = "VA85NH6QKH"
let volumeName = "Install ThunderTalk"
let r2 = "https://dl.entropinia.com/app"
let modelScope = "https://modelscope.cn/models/oulasong/ThunderTalk-Releases/resolve/master"
let github = "https://github.com/realAllenSong/ThunderTalk/releases/download"
let githubAPI = "https://api.github.com/repos/realAllenSong/ThunderTalk/releases/latest"

// MARK: - Words

let words: [String: [String]] = [
    // key: [English, Chinese]
    "title": ["Install ThunderTalk", "安装 ThunderTalk"],
    "sub": ["Speak. It types.", "开口，即成文字。"],
    "install": ["Install", "安装"],
    "finding": ["Finding the newest version", "正在查找最新版本"],
    "downloading": ["Downloading", "正在下载"],
    "checking": ["Checking the file", "正在核对文件"],
    "copying": ["Moving to Applications", "正在放进“应用程序”"],
    "done": ["Installed", "装好了"],
    "opening": ["Opening ThunderTalk…", "正在打开 ThunderTalk…"],
    "retry": ["Try again", "重试"],
    "quit": ["Quit", "退出"],
    "website": ["Open the website", "打开官网"],
    "running": ["ThunderTalk is open. Quit it to finish installing.", "ThunderTalk 正在运行，退出后才能完成安装。"],
    "quitinstall": ["Quit it and install", "退出并安装"],
    "e.network": ["The download did not get through. Check your connection and try again; it continues where it stopped.",
                  "下载没有成功。检查网络后重试，会从断开的地方继续。"],
    "e.space": ["Not enough free space. ThunderTalk needs about 2 GB to install.", "磁盘空间不够，安装需要约 2 GB。"],
    "e.trust": ["The file failed its security check and was not installed. Please try again later.",
                "文件没有通过安全检查，没有安装。请稍后再试。"],
    "e.running": ["ThunderTalk is still open. Quit it from the menu bar, then try again.", "ThunderTalk 还没退出。请从菜单栏退出它，再重试。"],
    "e.copy": ["ThunderTalk could not be moved to Applications.", "没能把 ThunderTalk 放进“应用程序”。"],
    "e.mac": ["ThunderTalk needs a Mac with Apple silicon and macOS 15 or later.", "ThunderTalk 需要 Apple 芯片的 Mac 和 macOS 15 或更新的系统。"],
]

func say(_ key: String, _ lang: String) -> String { (words[key] ?? [key, key])[lang == "zh" ? 1 : 0] }

enum Trouble: String, Error { case network, space, trust, running, copy, mac }

// MARK: - The release

struct Release { let tag, name, sha256: String; let size: Int64 }

let inChina = ["Asia/Shanghai", "Asia/Chongqing", "Asia/Chungking", "Asia/Harbin", "Asia/Urumqi", "Asia/Kashgar", "PRC"]
    .contains(TimeZone.current.identifier)

func matches(_ s: String, _ pattern: String) -> Bool { s.range(of: "^(?:\(pattern))$", options: .regularExpression) != nil }

/// Reads our mirrors' latest.json, or GitHub's release description.
func parseRelease(_ data: Data) -> Release? {
    guard let j = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
          let tag = (j["tag"] ?? j["tag_name"]) as? String, matches(tag, "v[0-9]+(\\.[0-9]+){1,3}") else { return nil }
    let name = "ThunderTalk-\(tag)-macOS.zip"
    var file = (j["assets"] as? [String: [String: Any]])?[name]
    if let list = j["assets"] as? [[String: Any]] { file = list.first { $0["name"] as? String == name } }
    guard let f = file, let size = (f["size"] as? NSNumber)?.int64Value, size > 1_000_000 else { return nil }
    let sha = ((f["sha256"] ?? f["digest"]) as? String ?? "").lowercased().replacingOccurrences(of: "sha256:", with: "")
    return matches(sha, "[0-9a-f]{64}") ? Release(tag: tag, name: name, sha256: sha, size: size) : nil
}

func fetchRelease() async throws -> Release {
    let ms = "\(modelScope)/latest.json", cf = "\(r2)/latest.json"
    for address in inChina ? [ms, cf, githubAPI] : [cf, githubAPI, ms] {
        var q = URLRequest(url: URL(string: address)!, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: 10)
        q.setValue("ThunderTalk-Installer", forHTTPHeaderField: "User-Agent")
        if let (data, r) = try? await URLSession.shared.data(for: q), (r as? HTTPURLResponse)?.statusCode == 200,
           let release = parseRelease(data) { return release }
        try Task.checkCancellation()
    }
    throw Trouble.network
}

func sources(_ r: Release) -> [URL] {
    let ms = "\(modelScope)/\(r.tag)/\(r.name)", cf = "\(r2)/\(r.tag)/\(r.name)", gh = "\(github)/\(r.tag)/\(r.name)"
    return (inChina ? [ms, cf, gh] : [gh, cf, ms]).map { URL(string: $0)! }
}

// MARK: - Download (streams to one file and continues it, from whichever source answers)

final class Download: NSObject, URLSessionDataDelegate {
    private let file: URL, total: Int64, progress: (Int64) -> Void
    private var handle: FileHandle?, have: Int64 = 0, wait: CheckedContinuation<Bool, Never>?

    init(to file: URL, total: Int64, progress: @escaping (Int64) -> Void) {
        self.file = file; self.total = total; self.progress = progress
    }

    func run(_ urls: [URL]) async -> Bool {
        for _ in 0..<2 {
            for url in urls where await attempt(url) { return true }
        }
        return false
    }

    private func attempt(_ url: URL) async -> Bool {
        if !FileManager.default.fileExists(atPath: file.path) { FileManager.default.createFile(atPath: file.path, contents: nil) }
        guard let h = try? FileHandle(forWritingTo: file) else { return false }
        handle = h
        have = Int64((try? h.seekToEnd()) ?? 0)
        if have == total { try? h.close(); return true }
        if have > total { try? h.truncate(atOffset: 0); have = 0 }
        let config = URLSessionConfiguration.ephemeral
        config.timeoutIntervalForRequest = 25          // no byte for 25 s: next source
        let queue = OperationQueue()
        queue.maxConcurrentOperationCount = 1
        let session = URLSession(configuration: config, delegate: self, delegateQueue: queue)
        var q = URLRequest(url: url)
        q.setValue("ThunderTalk-Installer", forHTTPHeaderField: "User-Agent")
        if have > 0 { q.setValue("bytes=\(have)-", forHTTPHeaderField: "Range") }
        let ok = await withCheckedContinuation { (c: CheckedContinuation<Bool, Never>) in
            wait = c
            session.dataTask(with: q).resume()
        }
        session.finishTasksAndInvalidate()
        try? h.close()
        return ok
    }

    func urlSession(_ s: URLSession, dataTask: URLSessionDataTask, didReceive r: URLResponse,
                    completionHandler done: @escaping (URLSession.ResponseDisposition) -> Void) {
        let http = r as? HTTPURLResponse
        if http?.statusCode == 206, http?.value(forHTTPHeaderField: "Content-Range")?.hasPrefix("bytes \(have)-") == true {
            done(.allow)
        } else if http?.statusCode == 200 {            // no resume here: from the start
            try? handle?.truncate(atOffset: 0)
            have = 0
            done(.allow)
        } else {
            done(.cancel)
        }
    }

    func urlSession(_ s: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
        do { try handle?.write(contentsOf: data) } catch { dataTask.cancel(); return }
        have += Int64(data.count)
        if have > total { dataTask.cancel(); return }
        progress(have)
    }

    func urlSession(_ s: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        wait?.resume(returning: error == nil && have == total)
        wait = nil
    }
}

func sha256(of file: URL) -> String {
    guard let h = try? FileHandle(forReadingFrom: file) else { return "" }
    defer { try? h.close() }
    var hash = SHA256()
    while let chunk = try? h.read(upToCount: 4 << 20), !chunk.isEmpty { hash.update(data: chunk) }
    return hash.finalize().map { String(format: "%02x", $0) }.joined()
}

/// Intact in every file, signed by our team under our identifier, and notarized by Apple.
func isOurs(_ app: URL) -> Bool {
    var code: SecStaticCode?, rule: SecRequirement?
    let text = "anchor apple generic and identifier \"\(bundleID)\" and certificate leaf[subject.OU] = \"\(teamID)\" and notarized"
    guard SecStaticCodeCreateWithPath(app as CFURL, [], &code) == errSecSuccess, let c = code,
          SecRequirementCreateWithString(text as CFString, [], &rule) == errSecSuccess else { return false }
    let flags = SecCSFlags(rawValue: kSecCSCheckAllArchitectures | kSecCSCheckNestedCode | kSecCSStrictValidate)
    return SecStaticCodeCheckValidity(c, flags, rule) == errSecSuccess
}

func version(_ app: URL) -> String {
    NSDictionary(contentsOf: app.appendingPathComponent("Contents/Info.plist"))?["CFBundleShortVersionString"] as? String ?? ""
}

@discardableResult
func run(_ tool: String, _ args: [String]) -> Bool {
    let p = Process()
    p.executableURL = URL(fileURLWithPath: tool)
    p.arguments = args
    p.standardError = FileHandle.nullDevice
    p.standardOutput = FileHandle.nullDevice
    guard (try? p.run()) != nil else { return false }
    p.waitUntilExit()
    return p.terminationStatus == 0
}

var supported: Bool {
    var arm: Int32 = 0, n = MemoryLayout<Int32>.size
    sysctlbyname("hw.optional.arm64", &arm, &n, nil, 0)
    return arm == 1 && ProcessInfo.processInfo.isOperatingSystemAtLeast(.init(majorVersion: 15, minorVersion: 0, patchVersion: 0))
}

// MARK: - The installation

enum Phase: Equatable { case welcome, finding, downloading, checking, copying, askQuit, done, failed(String) }

@MainActor
final class Installer: ObservableObject {
    @Published var phase: Phase = .welcome
    @Published var done: Int64 = 0
    @Published var total: Int64 = 0
    @Published var lang: String
    private let folder: URL
    private let headless: Bool
    private var ready: URL?
    private var last = Date.distantPast

    init(lang: String? = nil, folder: URL? = nil) {
        self.lang = lang ?? ((Locale.preferredLanguages.first ?? "").lowercased().hasPrefix("zh") ? "zh" : "en")
        headless = folder != nil
        let apps = URL(fileURLWithPath: "/Applications")
        self.folder = folder ?? (FileManager.default.isWritableFile(atPath: apps.path) ? apps
            : FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Applications"))
        if !supported { phase = .failed("e.mac") }
    }

    var target: URL { folder.appendingPathComponent("ThunderTalk.app") }
    var running: [NSRunningApplication] { headless ? [] : NSRunningApplication.runningApplications(withBundleIdentifier: bundleID) }

    func start() async {
        do {
            if ready == nil { ready = try await prepare() }
            if !running.isEmpty { phase = .askQuit; return }
            try await place()
        } catch let t as Trouble { phase = .failed("e." + t.rawValue) } catch { phase = .failed("e.network") }
    }

    /// The user's own click: ThunderTalk quits the way it does from its menu.
    func quitAndPlace() async {
        phase = .copying
        running.forEach { $0.terminate() }
        for _ in 0..<60 where !running.isEmpty { try? await Task.sleep(nanoseconds: 500_000_000) }
        if !running.isEmpty { phase = .failed("e.running"); return }
        do { try await place() } catch { phase = .failed("e.copy") }
    }

    private func prepare() async throws -> URL {
        phase = .finding
        let fm = FileManager.default
        let work = fm.urls(for: .cachesDirectory, in: .userDomainMask)[0].appendingPathComponent("ThunderTalk-Installer")
        try? fm.createDirectory(at: work, withIntermediateDirectories: true)
        try? fm.createDirectory(at: folder, withIntermediateDirectories: true)
        let free = (try? work.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]))?.volumeAvailableCapacityForImportantUsage
        if let free, free < 2_000_000_000 { throw Trouble.space }
        let release = try await fetchRelease()
        total = release.size
        phase = .downloading
        let zip = work.appendingPathComponent("\(release.sha256.prefix(12)).zip")       // a retry continues this file
        for old in (try? fm.contentsOfDirectory(at: work, includingPropertiesForKeys: nil)) ?? [] where old != zip {
            try? fm.removeItem(at: old)
        }
        let download = Download(to: zip, total: release.size) { n in
            Task { @MainActor [weak self] in
                guard let self, n == self.total || Date().timeIntervalSince(self.last) > 0.05 else { return }
                self.last = Date()
                self.done = max(self.done, n)
            }
        }
        guard await download.run(sources(release)) else { throw Trouble.network }
        phase = .checking
        let out = work.appendingPathComponent("app")
        let trusted = await Task.detached { () -> Bool in
            guard sha256(of: zip) == release.sha256 else { try? fm.removeItem(at: zip); return false }
            guard run("/usr/bin/ditto", ["-x", "-k", zip.path, out.path]) else { return false }
            return isOurs(out.appendingPathComponent("ThunderTalk.app"))
        }.value
        guard trusted else { try? fm.removeItem(at: out); throw Trouble.trust }
        try? fm.removeItem(at: zip)
        return out.appendingPathComponent("ThunderTalk.app")
    }

    private func place() async throws {
        guard let app = ready else { throw Trouble.copy }
        phase = .copying
        let fm = FileManager.default, target = self.target
        // Never put an older version over a newer one (a mirror that lags behind).
        let newer = fm.fileExists(atPath: target.path) && isOurs(target)
            && version(target).compare(version(app), options: .numeric) == .orderedDescending
        if !newer {
            let ok = await Task.detached { () -> Bool in
                let staged = target.deletingLastPathComponent().appendingPathComponent(".ThunderTalk-installing.app")
                try? fm.removeItem(at: staged)
                do {
                    try fm.moveItem(at: app, to: staged)
                    if fm.fileExists(atPath: target.path) {
                        _ = try fm.replaceItemAt(target, withItemAt: staged)        // atomic; the old one stays if this fails
                    } else {
                        try fm.moveItem(at: staged, to: target)
                    }
                    return true
                } catch {
                    if !fm.fileExists(atPath: app.path) { try? fm.moveItem(at: staged, to: app) }      // for Try again
                    return false
                }
            }.value
            guard ok else { throw Trouble.copy }
        }
        ready = nil
        try? fm.removeItem(at: app.deletingLastPathComponent())
        phase = .done
        if headless { return }
        rememberLanguage()
        try? await Task.sleep(nanoseconds: 900_000_000)
        let how = NSWorkspace.OpenConfiguration()
        how.activates = true
        _ = try? await NSWorkspace.shared.openApplication(at: target, configuration: how)
        try? await Task.sleep(nanoseconds: 700_000_000)
        ejectAndQuit()
    }

    /// First-run setup opens in the language used here. A saved choice in the app is never touched.
    private func rememberLanguage() {
        let home = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".thundertalk")
        guard !FileManager.default.fileExists(atPath: home.appendingPathComponent("settings.json").path) else { return }
        try? FileManager.default.createDirectory(at: home, withIntermediateDirectories: true)
        try? lang.write(to: home.appendingPathComponent("setup-language"), atomically: true, encoding: .utf8)
    }

    private func ejectAndQuit() {
        let volume = "/Volumes/" + volumeName
        if FileManager.default.fileExists(atPath: volume) {
            let p = Process()
            p.executableURL = URL(fileURLWithPath: "/bin/sh")
            p.arguments = ["-c", "sleep 2; /usr/bin/hdiutil detach \"$0\" >/dev/null 2>&1", volume]
            try? p.run()
        }
        NSApp.terminate(nil)
    }
}

// MARK: - The window

extension Color {
    init(_ hex: UInt32) { self.init(red: Double(hex >> 16 & 255) / 255, green: Double(hex >> 8 & 255) / 255, blue: Double(hex & 255) / 255) }
    static let paper = Color(0xFBFBFA), bone = Color(0xF3F1EC), ink = Color(0x111111), muted = Color(0x6B6963)
    static let accent = Color(0xD9480F), good = Color(0x2E7D4F), bad = Color(0xB42318), rule = Color(0xE4E0D6)
}

struct InkButton: ButtonStyle {
    var quiet = false
    func makeBody(configuration c: Configuration) -> some View {
        c.label.font(.system(size: 14, weight: .semibold)).foregroundColor(quiet ? .muted : .white)
            .frame(minWidth: quiet ? 70 : 168, minHeight: 42).padding(.horizontal, quiet ? 6 : 14)
            .background(RoundedRectangle(cornerRadius: 7).fill(quiet ? Color.clear : c.isPressed ? Color.black : Color.ink))
            .scaleEffect(c.isPressed ? 0.98 : 1)
            .contentShape(Rectangle())
    }
}

struct Tick: Shape {
    func path(in r: CGRect) -> Path {
        var p = Path()
        p.move(to: CGPoint(x: r.minX + r.width * 0.12, y: r.midY))
        p.addLine(to: CGPoint(x: r.minX + r.width * 0.4, y: r.maxY - r.height * 0.2))
        p.addLine(to: CGPoint(x: r.maxX - r.width * 0.08, y: r.minY + r.height * 0.16))
        return p
    }
}

struct Pane: View {
    @ObservedObject var it: Installer
    @State private var tick: CGFloat = 0
    @Environment(\.accessibilityReduceMotion) private var still

    private var fraction: Double { it.total > 0 ? min(1, Double(it.done) / Double(it.total)) : 0 }
    private func w(_ k: String) -> String { say(k, it.lang) }

    var body: some View {
        VStack(spacing: 0) {
            Image(nsImage: NSApp.applicationIconImage).resizable().frame(width: 104, height: 104).accessibilityHidden(true)
            Text(it.phase == .done ? w("done") : w("title"))
                .font(.custom(it.lang == "zh" ? "Songti SC" : "Charter", size: 32).weight(.bold)).foregroundColor(.ink).padding(.top, 14)
            Text(it.phase == .done ? w("opening") : w("sub")).font(.system(size: 14)).foregroundColor(.muted).padding(.top, 6)
            below.frame(height: 128, alignment: .top).padding(.top, 26)
        }
        .frame(width: 540, height: 430)
        .background(Color.paper)
        .animation(still ? nil : .easeOut(duration: 0.3), value: it.phase)
        .environment(\.colorScheme, .light)
    }

    @ViewBuilder private var below: some View {
        switch it.phase {
        case .welcome:
            VStack(spacing: 18) {
                HStack(spacing: 2) { choice("zh", "中文"); choice("en", "English") }
                    .padding(3).background(RoundedRectangle(cornerRadius: 9).fill(Color.bone))
                Button(w("install")) { Task { await it.start() } }.buttonStyle(InkButton()).keyboardShortcut(.defaultAction)
            }.transition(.opacity)
        case .finding, .downloading, .checking, .copying:
            VStack(spacing: 12) {
                ZStack(alignment: .leading) {
                    Capsule().fill(Color.rule)
                    Capsule().fill(Color.accent).frame(width: max(6, 360 * fraction)).animation(.linear(duration: 0.15), value: fraction)
                }.frame(width: 360, height: 6)
                Text(line).font(.system(size: 13).monospacedDigit()).foregroundColor(.muted)
            }.transition(.opacity).accessibilityElement(children: .combine)
        case .askQuit:
            note(w("running"), .ink) {
                Button(w("quitinstall")) { Task { await it.quitAndPlace() } }.buttonStyle(InkButton()).keyboardShortcut(.defaultAction)
            }
        case .failed(let key):
            note(w(key), .bad) {
                Button(w("quit")) { NSApp.terminate(nil) }.buttonStyle(InkButton(quiet: true))
                if key == "e.mac" {
                    Button(w("website")) { NSWorkspace.shared.open(URL(string: "https://thundertalk.entropinia.com")!) }.buttonStyle(InkButton())
                } else {
                    Button(w("retry")) { Task { await it.start() } }.buttonStyle(InkButton()).keyboardShortcut(.defaultAction)
                }
            }
        case .done:
            Tick().trim(from: 0, to: tick).stroke(Color.good, style: StrokeStyle(lineWidth: 4, lineCap: .round, lineJoin: .round))
                .frame(width: 44, height: 40)
                .onAppear { withAnimation(still ? nil : .easeOut(duration: 0.45)) { tick = 1 } }
        }
    }

    private var line: String {
        switch it.phase {
        case .downloading: return "\(w("downloading"))  \(it.done / 1_000_000) / \(it.total / 1_000_000) MB"
        case .checking: return w("checking")
        case .copying: return w("copying")
        default: return w("finding")
        }
    }

    private func choice(_ code: String, _ name: String) -> some View {
        Button { it.lang = code } label: {
            Text(name).font(.system(size: 14, weight: it.lang == code ? .semibold : .regular)).foregroundColor(.ink)
                .frame(width: 92, height: 34)
                .background(RoundedRectangle(cornerRadius: 7).fill(it.lang == code ? Color.white : Color.clear)
                    .shadow(color: .black.opacity(it.lang == code ? 0.12 : 0), radius: 2, y: 1))
                .contentShape(Rectangle())
        }.buttonStyle(.plain).accessibilityAddTraits(it.lang == code ? .isSelected : [])
    }

    private func note<B: View>(_ text: String, _ color: Color, @ViewBuilder _ buttons: () -> B) -> some View {
        VStack(spacing: 16) {
            Text(text).font(.system(size: 13)).foregroundColor(color).multilineTextAlignment(.center)
                .fixedSize(horizontal: false, vertical: true).frame(maxWidth: 400)
            HStack(spacing: 8) { buttons() }
        }.transition(.opacity)
    }
}

final class Delegate: NSObject, NSApplicationDelegate {
    var window: NSWindow?
    @MainActor func applicationDidFinishLaunching(_ n: Notification) {
        let w = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 540, height: 430),
                         styleMask: [.titled, .closable, .miniaturizable, .fullSizeContentView], backing: .buffered, defer: false)
        w.titlebarAppearsTransparent = true
        w.titleVisibility = .hidden
        w.title = "ThunderTalk"
        w.isMovableByWindowBackground = true
        w.backgroundColor = NSColor(Color.paper)
        w.appearance = NSAppearance(named: .aqua)
        w.isReleasedWhenClosed = false
        w.contentView = NSHostingView(rootView: Pane(it: Installer()).ignoresSafeArea())
        w.center()
        w.makeKeyAndOrderFront(nil)
        window = w
        NSApp.activate(ignoringOtherApps: true)
    }
    func applicationShouldTerminateAfterLastWindowClosed(_ a: NSApplication) -> Bool { true }
}

// MARK: - Entry

@main
struct Main {
    @MainActor static func main() async {
        let args = CommandLine.arguments
        func value(_ flag: String) -> String? {
            guard let i = args.firstIndex(of: flag), i + 1 < args.count else { return nil }
            return args[i + 1]
        }
        if let file = value("--parse") {                     // tests: read a manifest, print what would be installed
            let r = FileManager.default.contents(atPath: file).flatMap(parseRelease)
            print(r.map { "\($0.tag) \($0.name) \($0.size) \($0.sha256)\n" + sources($0).map(\.absoluteString).joined(separator: "\n") } ?? "none")
            exit(r == nil ? 1 : 0)
        }
        if let app = value("--verify") { exit(isOurs(URL(fileURLWithPath: app)) ? 0 : 1) }
        if let folder = value("--install-to") {
            let it = Installer(lang: value("--lang"), folder: URL(fileURLWithPath: folder))
            if it.phase == .welcome { await it.start() }
            print(it.phase == .done ? "installed \(version(it.target))" : "\(it.phase)")
            exit(it.phase == .done ? 0 : 1)
        }
        if let folder = value("--render") {                  // pictures of every state, without a window
            _ = NSApplication.shared
            NSApp.setActivationPolicy(.prohibited)
            NSApp.applicationIconImage = NSImage(contentsOfFile: value("--icon") ?? "") ?? NSApp.applicationIconImage
            for lang in ["zh", "en"] {
                for (name, phase) in [("1-welcome", Phase.welcome), ("2-downloading", .downloading), ("3-running", .askQuit),
                                      ("4-failed", .failed("e.network")), ("5-mac", .failed("e.mac")), ("6-done", .done)] {
                    let it = Installer(lang: lang, folder: URL(fileURLWithPath: folder))
                    it.phase = phase; it.total = 275_000_000; it.done = 118_000_000
                    let view = NSHostingView(rootView: Pane(it: it))
                    view.frame = NSRect(x: 0, y: 0, width: 540, height: 430)
                    let w = NSWindow(contentRect: view.frame, styleMask: [.borderless], backing: .buffered, defer: false)
                    w.contentView = view
                    view.layoutSubtreeIfNeeded()
                    try? await Task.sleep(nanoseconds: 700_000_000)
                    guard let rep = view.bitmapImageRepForCachingDisplay(in: view.bounds) else { continue }
                    view.cacheDisplay(in: view.bounds, to: rep)
                    try? rep.representation(using: .png, properties: [:])?.write(to: URL(fileURLWithPath: "\(folder)/\(lang)-\(name).png"))
                }
            }
            exit(0)
        }
        let app = NSApplication.shared, delegate = Delegate()
        app.delegate = delegate
        app.setActivationPolicy(.regular)
        let menu = NSMenu(), item = NSMenuItem(), sub = NSMenu()
        sub.addItem(withTitle: "Quit", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        item.submenu = sub
        menu.addItem(item)
        app.mainMenu = menu
        withExtendedLifetime(delegate) { app.run() }
    }
}
