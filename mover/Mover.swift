// The first thing a new user sees: ThunderTalk moving into Applications and opening itself.
//
// Double-clicked inside the disk image, the app is not started there (that takes far longer, and
// permissions and updates would belong to a copy that disappears). tools/runtime_hook.py hands
// over to this small native window instead: it copies the app out, checks the copy, opens it and
// puts the disk image away. Nothing is downloaded. A copy macOS runs from a hidden place (opened
// in Downloads, say) gets the same window, but asks first: drag the icon across, or click.
//
// Built into the app by build_macos.py add_mover(). Checks: --into <folder> [--headless]
// [--old <pid> --lock <file>] (a stand-in for the open ThunderTalk), --render, --film.

import AppKit
import CoreAudio
import Security
import SwiftUI

let bundleID = "com.thundertalk.app"
let teamID = "VA85NH6QKH"
let isZh = (Locale.preferredLanguages.first ?? "").lowercased().hasPrefix("zh")

let words: [String: [String]] = [
    // key: [English, Chinese]
    "title": ["Install ThunderTalk", "安装 ThunderTalk"],
    "sub": ["Speak. It types.", "开口，即成文字。"],
    "drag": ["Drag the icon to Applications, or click Install. It opens by itself.", "把图标拖进“应用程序”，或者点“安装”，装好会自动打开。"],
    "applications": ["Applications", "应用程序"],
    "install": ["Install", "安装"],
    "later": ["Not now", "暂时不用"],
    "installing": ["Installing ThunderTalk", "正在安装 ThunderTalk"],
    "copying": ["Moving to Applications", "正在放进“应用程序”"],
    "checking": ["Checking the copy", "正在核对"],
    "done": ["Installed", "装好了"],
    "opening": ["Opening ThunderTalk…", "正在打开 ThunderTalk…"],
    "almost": ["Ready when you are", "等你忙完就好"],
    "busy": ["ThunderTalk is recording or working. The new version goes in by itself when it is done.", "ThunderTalk 正在录音或处理任务，结束后会自动换上新版。"],
    "dontwait": ["Don't wait", "不等了，现在就装"],
    "notyet": ["Not installed yet", "还没有装好"],
    "retry": ["Try again", "重试"],
    "quit": ["Quit", "退出"],
    "folder": ["Open Applications", "打开“应用程序”"],
    "e.space": ["Not enough free space. ThunderTalk needs about 1.5 GB to install.", "磁盘空间不够，安装需要约 1.5 GB。"],
    "e.trust": ["The copy did not pass its security check. Please download ThunderTalk again.", "文件没有通过安全检查，请重新下载 ThunderTalk。"],
    "e.running": ["ThunderTalk is still open. Quit it from the menu bar, then try again.", "ThunderTalk 还没退出。请从菜单栏退出它，再重试。"],
    "e.copy": ["ThunderTalk could not be moved. You can also drag it into Applications yourself.", "没能把 ThunderTalk 放进去。你也可以自己把它拖进“应用程序”。"],
]

func say(_ key: String, _ zh: Bool) -> String { (words[key] ?? [key, key])[zh ? 1 : 0] }

enum Trouble: String, Error { case space, trust, running, copy }
enum Phase: Equatable { case welcome, copying, checking, waiting, done, failed(String) }

// MARK: - Is the open ThunderTalk in the middle of something?

/// macOS says whether a process is taking sound in; this works for every version of ThunderTalk.
func isRecording(_ pid: pid_t) -> Bool {
    func at(_ s: AudioObjectPropertySelector) -> AudioObjectPropertyAddress {
        AudioObjectPropertyAddress(mSelector: s, mScope: kAudioObjectPropertyScopeGlobal, mElement: kAudioObjectPropertyElementMain)
    }
    var pid = pid, process = AudioObjectID(0), size = UInt32(MemoryLayout<AudioObjectID>.size)
    var find = at(kAudioHardwarePropertyTranslatePIDToProcessObject), input = at(kAudioProcessPropertyIsRunningInput)
    guard AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &find, UInt32(MemoryLayout<pid_t>.size), &pid, &size, &process) == noErr,
          process != 0 else { return false }
    var on = UInt32(0)
    size = 4
    return AudioObjectGetPropertyData(process, &input, 0, nil, &size, &on) == noErr && on != 0
}

/// 1.29 and later hold a lock on this file while they dictate, transcribe or make sound
/// (BusyLock in thundertalk/core/relocate.py). The lock goes with the process, so it is never stale.
nonisolated(unsafe) var busyLock = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/Caches/thundertalk/busy.lock").path
func isLocked(_ path: String) -> Bool {
    let f = open(path, O_RDONLY)
    guard f >= 0 else { return false }
    defer { close(f) }
    if flock(f, LOCK_SH | LOCK_NB) == 0 { flock(f, LOCK_UN); return false }
    return errno == EWOULDBLOCK
}

func working(_ apps: [NSRunningApplication]) -> Bool { apps.contains { isRecording($0.processIdentifier) } || isLocked(busyLock) }

// MARK: - Files

/// Where the app really is: macOS may run a quarantined app from a hidden read-only copy.
func original(_ app: URL) -> URL {
    typealias Resolve = @convention(c) (CFURL, UnsafeMutablePointer<Unmanaged<CFError>?>?) -> Unmanaged<CFURL>?
    guard app.path.contains("/AppTranslocation/"), let lib = dlopen("/System/Library/Frameworks/Security.framework/Security", RTLD_LAZY),
          let f = dlsym(lib, "SecTranslocateCreateOriginalPathForURL") else { return app }
    return unsafeBitCast(f, to: Resolve.self)(app as CFURL, nil)?.takeRetainedValue() as URL? ?? app
}

/// "/Volumes/ThunderTalk 1.29.0" when the app sits in a read-only image there.
func diskImage(_ app: URL) -> String? {
    let parts = app.pathComponents
    guard parts.count > 3, parts[1] == "Volumes" else { return nil }
    let volume = "/Volumes/" + parts[2]
    return (try? URL(fileURLWithPath: volume).resourceValues(forKeys: [.volumeIsReadOnlyKey]))?.volumeIsReadOnly == true ? volume : nil
}

/// Signed by our Developer ID team, with every file intact.
func isOurs(_ app: URL) -> Bool {
    var code: SecStaticCode?, need: SecRequirement?
    let rule = "anchor apple generic and identifier \"\(bundleID)\" and certificate leaf[subject.OU] = \"\(teamID)\""
    guard SecStaticCodeCreateWithPath(app as CFURL, [], &code) == errSecSuccess, let code,
          SecRequirementCreateWithString(rule as CFString, [], &need) == errSecSuccess else { return false }
    return SecStaticCodeCheckValidity(code, SecCSFlags(rawValue: kSecCSStrictValidate | kSecCSCheckNestedCode | kSecCSCheckAllArchitectures), need) == errSecSuccess
}

/// The signature's own fingerprint: equal means the same build.
func fingerprint(_ app: URL) -> Data? {
    var code: SecStaticCode?, info: CFDictionary?
    guard SecStaticCodeCreateWithPath(app as CFURL, [], &code) == errSecSuccess, let code,
          SecCodeCopySigningInformation(code, [], &info) == errSecSuccess else { return nil }
    return (info as? [String: Any])?[kSecCodeInfoUnique as String] as? Data
}

func version(_ app: URL) -> String {
    NSDictionary(contentsOf: app.appendingPathComponent("Contents/Info.plist"))?["CFBundleShortVersionString"] as? String ?? "0"
}

func size(_ app: URL) -> Int64 {
    var n: Int64 = 0
    for case let f as URL in FileManager.default.enumerator(at: app, includingPropertiesForKeys: [.fileSizeKey]) ?? .init() {
        n += Int64((try? f.resourceValues(forKeys: [.fileSizeKey]))?.fileSize ?? 0)
    }
    return n
}

final class Count { var bytes: Int64 = 0; let tell: (Int64) -> Void; init(_ f: @escaping (Int64) -> Void) { tell = f } }

/// A full copy (links, attributes, permissions) that reports the bytes finished so far.
func copy(_ from: URL, _ to: URL, _ tell: @escaping (Int64) -> Void) -> Bool {
    let state = copyfile_state_alloc(), count = Unmanaged.passRetained(Count(tell))
    defer { copyfile_state_free(state); count.release() }
    let step: copyfile_callback_t = { what, stage, _, _, to, context in
        if stage == COPYFILE_ERR { return COPYFILE_QUIT }
        if what == COPYFILE_RECURSE_FILE, stage == COPYFILE_FINISH, let to, let context {
            var s = stat()
            let c = Unmanaged<Count>.fromOpaque(context).takeUnretainedValue()
            if lstat(to, &s) == 0, s.st_mode & S_IFMT == S_IFREG { c.bytes += s.st_size; c.tell(c.bytes) }
        }
        return COPYFILE_CONTINUE
    }
    copyfile_state_set(state, UInt32(COPYFILE_STATE_STATUS_CB), unsafeBitCast(step, to: UnsafeRawPointer.self))
    copyfile_state_set(state, UInt32(COPYFILE_STATE_STATUS_CTX), count.toOpaque())
    return copyfile(from.path, to.path, state, copyfile_flags_t(COPYFILE_ALL | COPYFILE_RECURSIVE | COPYFILE_NOFOLLOW)) == 0
}

// MARK: - The move

@MainActor final class Mover: ObservableObject {
    @Published var phase = Phase.welcome
    @Published var done: Int64 = 0
    @Published var total: Int64 = 0
    var zh: Bool
    var rehearsal = false                                 // --film: the window without the work
    var fromImage: Bool                                   // no question then: opening it there was the request
    let app: URL, image: String?, folder: URL, quiet: Bool
    private var last = Date.distantPast

    /// ``folder`` is for checks: that copy is not opened and no running app is touched.
    init(app: URL, folder: URL? = nil, zh: Bool = isZh) {
        self.app = app; self.zh = zh
        let place = original(app)
        image = diskImage(place)
        fromImage = image != nil
        quiet = folder != nil
        let apps = URL(fileURLWithPath: "/Applications")
        self.folder = folder ?? (FileManager.default.isWritableFile(atPath: apps.path) ? apps
            : FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Applications"))
    }

    var target: URL { folder.appendingPathComponent("ThunderTalk.app") }
    /// "Don't wait": the user would rather have the new version than the recording or job.
    var dontWait = false
    var old: NSRunningApplication?                    // checks only
    var running: [NSRunningApplication] {
        if let old { return old.isTerminated ? [] : [old] }
        return quiet ? [] : NSRunningApplication.runningApplications(withBundleIdentifier: bundleID).filter {
            $0.processIdentifier != getpid() && $0.activationPolicy != .prohibited }          // not an agent's hidden --mcp or --cli
    }

    func start() async {
        if rehearsal { phase = .copying; return }
        // The same build is there already (they dragged it first, or opened the image again): just open that one.
        if FileManager.default.fileExists(atPath: target.path), let here = fingerprint(app), here == fingerprint(target) {
            if let open = running.first { open.activate(); return leave() }
            return await open()
        }
        await place()
    }

    /// The double-click was the yes: an open ThunderTalk quits the way it does from its menu, with
    /// nothing to click. Only a dictation or a job is waited for.
    private func quitOld() async throws {
        while !dontWait, !running.isEmpty, working(running) {
            if phase != .waiting { phase = .waiting; if quiet { print("waiting") } }
            try? await Task.sleep(nanoseconds: 300_000_000)
        }
        phase = .checking
        running.forEach { $0.terminate() }
        for _ in 0..<150 where !running.isEmpty { try? await Task.sleep(nanoseconds: 200_000_000) }
        if !running.isEmpty { throw Trouble.running }
    }

    private func place() async {
        done = 0; phase = .copying
        let app = self.app, target = self.target, folder = self.folder
        do {
            try? FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            let newer = await Task.detached { FileManager.default.fileExists(atPath: target.path)
                && version(target).compare(version(app), options: .numeric) == .orderedDescending && isOurs(target) }.value
            if !newer {                                   // never an older version over a newer one
                total = await Task.detached { size(app) }.value
                let free = (try? folder.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]))?.volumeAvailableCapacityForImportantUsage
                if let free, free < total * 2 { throw Trouble.space }
                let staged = folder.appendingPathComponent(".ThunderTalk-moving-\(getpid()).app")
                defer { try? FileManager.default.removeItem(at: staged) }
                let copied = await Task.detached { copy(app, staged) { n in
                    Task { @MainActor [weak self] in
                        guard let self, Date().timeIntervalSince(self.last) > 0.03 || n >= self.total else { return }
                        self.last = Date(); self.done = max(self.done, n)
                    }
                } }.value
                guard copied else { throw Trouble.copy }
                phase = .checking
                let good = await Task.detached { () -> Bool in
                    let p = Process()                     // macOS asked about the download when it was opened; once is enough
                    p.executableURL = URL(fileURLWithPath: "/usr/bin/xattr")
                    p.arguments = ["-dr", "com.apple.quarantine", staged.path]
                    p.standardError = FileHandle.nullDevice
                    try? p.run(); p.waitUntilExit()
                    return isOurs(staged)
                }.value
                guard good else { throw Trouble.trust }
                try await quitOld()                       // last, so the old one is away for a moment only
                do {
                    if FileManager.default.fileExists(atPath: target.path) {
                        _ = try FileManager.default.replaceItemAt(target, withItemAt: staged)       // the old one stays if this fails
                    } else { try FileManager.default.moveItem(at: staged, to: target) }
                } catch { throw Trouble.copy }
            }
            await open()
        } catch { phase = .failed("e." + ((error as? Trouble) ?? .copy).rawValue) }
    }

    private func open() async {
        phase = .done
        if quiet { return }
        try? await Task.sleep(nanoseconds: 900_000_000)
        let how = NSWorkspace.OpenConfiguration()
        how.activates = true
        how.createsNewApplicationInstance = true          // this window belongs to the same bundle id
        guard let opened = try? await NSWorkspace.shared.openApplication(at: target, configuration: how) else { phase = .failed("e.copy"); return }
        // Stay until ThunderTalk is really on screen, so there is never a moment with nothing there.
        for _ in 0..<150 where !onScreen(opened.processIdentifier) { try? await Task.sleep(nanoseconds: 100_000_000) }
        for case let sheet as Sheet in NSApp.windows { await sheet.leave() }
        leave()
    }

    private func onScreen(_ pid: pid_t) -> Bool {
        let all = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID) as? [[String: Any]] ?? []
        return all.contains { w in
            w[kCGWindowOwnerPID as String] as? pid_t == pid && w[kCGWindowLayer as String] as? Int == 0
                && ((w[kCGWindowBounds as String] as? [String: Any])?["Width"] as? Double ?? 0) > 300
        }
    }

    /// Ends, and puts the disk image away once this program no longer runs from it.
    private func leave() {
        if let image {
            let p = Process()
            p.executableURL = URL(fileURLWithPath: "/bin/sh")
            p.currentDirectoryURL = URL(fileURLWithPath: "/")
            p.arguments = ["-c", "for i in 1 2 3 4 5 6; do sleep 1; /usr/bin/hdiutil detach \"$0\" >/dev/null 2>&1 && exit; done", image]
            try? p.run()
        }
        NSApp.terminate(nil)
    }

    /// "Not now": the app runs from where it is.
    func stay() {
        setenv("THUNDERTALK_STAY", "1", 1)
        setenv("PYINSTALLER_RESET_ENVIRONMENT", "1", 1)
        let exe = app.appendingPathComponent("Contents/MacOS/ThunderTalk").path
        var args: [UnsafeMutablePointer<CChar>?] = [strdup(exe), nil]
        execv(exe, &args)
        NSApp.terminate(nil)
    }
}

// MARK: - The window

extension Color {
    init(_ hex: UInt32) { self.init(red: Double(hex >> 16 & 255) / 255, green: Double(hex >> 8 & 255) / 255, blue: Double(hex & 255) / 255) }
    static let paper = Color(0xFBFBFA), bone = Color(0xF1EFE9), ink = Color(0x111111), muted = Color(0x6B6963)
    static let accent = Color(0xD9480F), good = Color(0x2E7D4F), bad = Color(0xB42318), dot = Color(0xC9C4B8)
}

let paneSize = CGSize(width: 720, height: 456)
let iconHome = CGPoint(x: 186, y: 226), folderHome = CGPoint(x: 534, y: 226), centre = CGPoint(x: 360, y: 196)

struct InkButton: ButtonStyle {
    var quiet = false
    func makeBody(configuration c: Configuration) -> some View {
        c.label.font(.system(size: 14, weight: .semibold)).foregroundColor(quiet ? .muted : .white)
            .frame(minWidth: quiet ? 70 : 148, minHeight: 42).padding(.horizontal, quiet ? 6 : 14)
            .background(RoundedRectangle(cornerRadius: 9, style: .continuous).fill(quiet ? Color.clear : Color.ink))
            .opacity(c.isPressed ? 0.8 : 1).scaleEffect(c.isPressed ? 0.97 : 1)
            .animation(.easeOut(duration: 0.12), value: c.isPressed)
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

/// One row of marks with two jobs. Between the icon and the folder it is a dotted path that sounds
/// where the icon passes; after the drop it widens into a voice, and each bar is a share of the download.
struct Voice: View, Animatable {
    var spread: Double          // 0 the path, 1 the progress
    var fraction: Double
    var pull: Double            // how hard the icon is being moved, 0...1
    var at: Double              // where it is
    var busy: Double            // 1 while there is work without a number
    var time: Double

    typealias Two = AnimatablePair<Double, Double>
    var animatableData: AnimatablePair<Two, AnimatablePair<Two, Double>> {
        get { .init(.init(spread, fraction), .init(.init(pull, at), busy)) }
        set { spread = newValue.first.first; fraction = newValue.first.second
              pull = newValue.second.first.first; at = newValue.second.first.second; busy = newValue.second.second }
    }

    static let count = 52
    static let shape: [Double] = (0..<count).map { i in
        let u = Double(i), phrase = abs(sin(u * 0.19 + 0.35)), syllable = 0.35 + 0.65 * abs(sin(u * 0.83 + 0.6))
        return 6 + 42 * phrase * syllable * (0.75 + 0.25 * sin(u * 2.3))
    }

    var body: some View {
        Canvas { g, _ in
            for i in 0..<Self.count {
                let u = Double(i) / Double(Self.count - 1)
                let x = (264 + 192 * u) * (1 - spread) + (118 + 484 * u) * spread
                let y = 226 * (1 - spread) + 304 * spread
                // the path: a slow nudge to the right, louder around a moving icon
                let nudge = exp(-pow((u - (time.truncatingRemainder(dividingBy: 3.2) / 1.5)) / 0.11, 2)) * (1 - pull)
                let near = exp(-pow((x - at) / 58, 2)) * pull
                let path = 7 * nudge + 40 * near * (0.45 + 0.55 * abs(sin(time * 8 + Double(i) * 1.7)))
                // the progress
                let level = min(1, max(0, fraction * Double(Self.count) - Double(i)))
                let breath = 1 + 0.13 * sin(time * 3.1 + Double(i) * 0.75)
                let ripple = 0.55 + 0.45 * sin(time * 6 - Double(i) * 0.42)
                let voice = Self.shape[i] * level * (breath * (1 - busy) + ripple * busy)
                let h = 4 + path * (1 - spread) + voice * spread, width = 4 + 0.8 * spread
                let shown = i % 2 == 0 ? 1 : spread
                let colour: Color = spread < 0.5 ? (path > 4 ? .ink : .dot) : level >= 1 ? .ink : level > 0 ? .accent : .dot
                g.fill(Path(roundedRect: CGRect(x: x - width / 2, y: y - h / 2, width: width, height: h), cornerRadius: width / 2),
                       with: .color(colour.opacity(shown)))
            }
        }.allowsHitTesting(false).accessibilityHidden(true)
    }
}

/// Everything that is not a control moves the window.
struct Ground: NSViewRepresentable {
    final class V: NSView { override func mouseDown(with e: NSEvent) { window?.performDrag(with: e) } }
    func makeNSView(context: Context) -> V { V() }
    func updateNSView(_ v: V, context: Context) {}
}

/// Holds the icon: plain mouse events, so a drag starts at once and never moves the window instead.
struct Grip: NSViewRepresentable {
    var moved: (CGSize) -> Void
    var released: (_ to: CGSize, _ speed: Double, _ clicks: Int) -> Void
    final class V: NSView {
        var grip: Grip?
        private var from = NSPoint.zero, last = (x: 0.0, t: 0.0), speed = 0.0
        override var mouseDownCanMoveWindow: Bool { false }
        override func acceptsFirstMouse(for e: NSEvent?) -> Bool { true }
        override func resetCursorRects() { addCursorRect(bounds, cursor: .openHand) }
        private func gone(_ e: NSEvent) -> CGSize { CGSize(width: e.locationInWindow.x - from.x, height: from.y - e.locationInWindow.y) }
        override func mouseDown(with e: NSEvent) { from = e.locationInWindow; last = (from.x, e.timestamp); speed = 0 }
        override func mouseDragged(with e: NSEvent) {
            if e.timestamp > last.t { speed = (e.locationInWindow.x - last.x) / (e.timestamp - last.t) }
            last = (e.locationInWindow.x, e.timestamp)
            grip?.moved(gone(e))
        }
        override func mouseUp(with e: NSEvent) { grip?.released(gone(e), e.timestamp - last.t < 0.1 ? speed : 0, e.clickCount) }
    }
    func makeNSView(context: Context) -> V { let v = V(); v.grip = self; return v }
    func updateNSView(_ v: V, context: Context) { v.grip = self }
}

struct Pane: View {
    @ObservedObject var it: Mover
    @State private var dropped: Bool            // the icon went into the folder
    @State private var arrived: Bool            // the row and the folder took their working places
    @State private var drag = CGSize.zero
    @State private var held = false
    @State private var bump = false
    @State private var shown: Bool
    @State private var tick: CGFloat = 0
    @State private var overClose = false
    @Environment(\.accessibilityReduceMotion) private var still

    init(it: Mover, shown: Bool = false) {
        self.it = it
        let working = it.phase != .welcome
        _dropped = State(initialValue: working); _arrived = State(initialValue: working); _shown = State(initialValue: shown)
    }

    private var fraction: Double {
        switch it.phase {
        case .checking, .done: return 1
        default: return it.total > 0 ? min(1, Double(it.done) / Double(it.total)) : 0
        }
    }
    private var done: Bool { it.phase == .done }
    private var over: Bool { iconHome.x + drag.width > 430 && abs(drag.height) < 130 }
    private func w(_ k: String) -> String { say(k, it.zh) }
    private func spring(_ response: Double, _ damping: Double) -> Animation { still ? .easeOut(duration: 0.2) : .spring(response: response, dampingFraction: damping) }

    var body: some View {
        ZStack(alignment: .topLeading) {
            Color.paper
            Ground()
            words.position(x: 360, y: 88)
            Group {
                TimelineView(.animation(minimumInterval: 1 / 60, paused: still)) { t in
                    Voice(spread: arrived ? 1 : 0, fraction: fraction, pull: held ? 1 : 0, at: iconHome.x + drag.width,
                          busy: it.phase == .checking ? 1 : 0,
                          time: still ? 0 : t.date.timeIntervalSinceReferenceDate.truncatingRemainder(dividingBy: 3200))
                        .animation(.linear(duration: 0.18), value: fraction)
                        .animation(.easeInOut(duration: 0.35), value: it.phase)
                        .animation(.easeOut(duration: 0.22), value: held)
                }.opacity(shown ? 1 : 0)
                folder
            }
            icon
            if !dropped && !it.fromImage { Grip(moved: move, released: release).frame(width: 124, height: 124).position(iconHome) }
            controls.frame(width: 720, height: 100, alignment: .top).position(x: 360, y: arrived ? 396 : 405)
            close.position(x: 26, y: 26)
        }
        .frame(width: paneSize.width, height: paneSize.height)
        .clipShape(RoundedRectangle(cornerRadius: 22, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: 22, style: .continuous).strokeBorder(Color.black.opacity(0.09), lineWidth: 1).allowsHitTesting(false))
        .environment(\.colorScheme, .light)
        .onAppear {
            withAnimation(spring(0.6, 0.8).delay(0.05)) { shown = true }
            if it.fromImage && it.phase == .welcome { after(0.75) { install() } }       // opening it here was the request
        }
    }

    // The title says where things stand; it changes in place.
    private var words: some View {
        let (title, line): (String, String) = {
            switch it.phase {
            case .done: return (w("done"), w("opening"))
            case .waiting: return (w("almost"), w("sub"))
            case .failed: return (w("notyet"), w("sub"))
            default: return dropped || it.fromImage ? (w("installing"), w("sub")) : (w("title"), w("drag"))
            }
        }()
        return VStack(spacing: 9) {
            Text(title).font(.custom(it.zh ? "Songti SC" : "Charter", size: 31).weight(.bold)).foregroundColor(.ink)
                .id(title).transition(.opacity)
            Text(line).font(.system(size: 14)).foregroundColor(.muted).id(line).transition(.opacity)
        }
        .fixedSize().allowsHitTesting(false)
        .animation(.easeInOut(duration: 0.3), value: title + line)
        .opacity(shown ? 1 : 0).offset(y: shown || still ? 0 : 8)
    }

    private var icon: some View {
        let inside = dropped && !done
        let p = done ? centre : inside ? (arrived ? centre : folderHome) : CGPoint(x: iconHome.x + drag.width, y: iconHome.y + drag.height)
        return VStack(spacing: 8) {
            Image(nsImage: NSApp.applicationIconImage).resizable().frame(width: 116, height: 116)
                .shadow(color: .black.opacity(held ? 0.24 : 0), radius: held ? 16 : 0, y: held ? 10 : 0)
                .overlay(badge, alignment: .bottomTrailing)
        }
        .scaleEffect(inside ? 0.22 : done ? 1.08 : held ? (over ? 0.86 : 1.05) : shown || still ? 1 : 0.86)
        .opacity(inside ? 0 : shown ? 1 : 0)
        .allowsHitTesting(false)
        .position(p)
        .accessibilityHidden(true)                       // the Install button does the same
        .overlay(alignment: .topLeading) {
            Text("ThunderTalk").font(.system(size: 13)).foregroundColor(.muted).fixedSize()
                .position(x: iconHome.x, y: 306).opacity(shown && !dropped ? 1 : 0).allowsHitTesting(false)
        }
    }

    private var badge: some View {
        ZStack {
            Circle().fill(Color.good).overlay(Circle().strokeBorder(Color.paper, lineWidth: 3))
            Tick().trim(from: 0, to: tick).stroke(Color.white, style: StrokeStyle(lineWidth: 3, lineCap: .round, lineJoin: .round)).padding(10)
        }
        .frame(width: 38, height: 38).scaleEffect(done ? 1 : 0.2).opacity(done ? 1 : 0).offset(x: 5, y: 5)
        .animation(spring(0.4, 0.66).delay(0.22), value: done)
        .onChange(of: done) { _, on in if on { withAnimation(.easeOut(duration: 0.35).delay(still ? 0 : 0.4)) { tick = 1 } } }
        .onAppear { if done { tick = 1 } }
    }

    private var folder: some View {
        VStack(spacing: 0) {
            Image(nsImage: Self.applications).resizable().frame(width: 116, height: 116)
                .scaleEffect(done ? 0.6 : bump ? 1.13 : held && over ? 1.09 : 1)
                .animation(spring(0.32, 0.6), value: held && over)
        }
        .opacity(done ? 0 : shown ? 1 : 0)
        .position(arrived ? centre : folderHome)
        .allowsHitTesting(false).accessibilityHidden(true)
        .overlay(alignment: .topLeading) {
            Text(w("applications")).font(.system(size: 13)).foregroundColor(.muted).fixedSize()
                .position(x: folderHome.x, y: 306).opacity(shown && !dropped ? 1 : 0)
        }
    }
    static let applications: NSImage = {
        let i = NSWorkspace.shared.icon(forFile: "/Applications"); i.size = NSSize(width: 256, height: 256); return i
    }()

    // Dragging. Let go anywhere near the folder and it goes in; anywhere else and it comes back.
    private func move(_ by: CGSize) {
        guard !dropped, held || hypot(by.width, by.height) > 3 else { return }
        if !held {
            withAnimation(spring(0.25, 0.7)) { held = true }
            NSCursor.closedHand.push()
        }
        drag = CGSize(width: min(max(by.width, 64 - iconHome.x), paneSize.width - 64 - iconHome.x),
                      height: min(max(by.height, 64 - iconHome.y), paneSize.height - 64 - iconHome.y))
    }

    private func release(_ to: CGSize, _ speed: Double, _ clicks: Int) {
        guard !dropped else { return }
        if held {
            NSCursor.pop()
            if over || speed > 500 && iconHome.x + to.width + speed * 0.25 > 430 { return install() }        // or a throw
            withAnimation(spring(0.45, 0.7)) { held = false; drag = .zero }
            return
        }
        if clicks > 1 { return install() }
        withAnimation(spring(0.28, 0.7)) { drag = CGSize(width: 34, height: 0) }          // a click: show which way it goes
        after(0.2) { if !held && !dropped { withAnimation(spring(0.5, 0.6)) { drag = .zero } } }
    }

    private func install() {
        guard !dropped else { return }
        Task { await it.start() }                         // the work starts now, behind the movement
        let near = held                                   // let go at the folder, or a click from across the window
        withAnimation(spring(near ? 0.32 : 0.62, 0.86)) { dropped = true; held = false }
        after(near ? 0.16 : 0.34) { withAnimation(spring(0.2, 0.6)) { bump = true } }
        after(near ? 0.32 : 0.5) { withAnimation(spring(0.4, 0.6)) { bump = false } }
        after(near ? 0.42 : 0.62) { withAnimation(spring(0.7, 0.86)) { arrived = true } }
    }
    private func after(_ s: Double, _ f: @escaping () -> Void) { DispatchQueue.main.asyncAfter(deadline: .now() + (still ? 0 : s), execute: f) }

    @ViewBuilder private var controls: some View {
        ZStack {
            switch it.phase {
            case .welcome:
                if !it.fromImage {
                    HStack(spacing: 8) {
                        Button(w("later")) { it.stay() }.buttonStyle(InkButton(quiet: true))
                        Button(w("install")) { install() }.buttonStyle(InkButton()).keyboardShortcut(.defaultAction)
                    }.opacity(shown ? 1 : 0).disabled(dropped).transition(.opacity)
                }
            case .copying, .checking:
                Text(w(it.phase == .copying ? "copying" : "checking")).font(.system(size: 13)).foregroundColor(.muted).transition(.opacity)
            case .waiting:
                note(w("busy"), .ink) {
                    Button(w("dontwait")) { it.dontWait = true }.buttonStyle(InkButton(quiet: true))
                }
            case .failed(let key):
                note(w(key), .bad) {
                    Button(w("folder")) { NSWorkspace.shared.open(URL(fileURLWithPath: "/Applications")) }.buttonStyle(InkButton(quiet: true))
                    Button(w("retry")) { Task { await it.start() } }.buttonStyle(InkButton()).keyboardShortcut(.defaultAction)
                }
            case .done: EmptyView()
            }
        }.animation(.easeInOut(duration: 0.25), value: it.phase)
    }

    private var close: some View {
        Button { NSApp.terminate(nil) } label: {
            ZStack {
                Circle().fill(Color(0xFF5F57)).overlay(Circle().strokeBorder(Color.black.opacity(0.12), lineWidth: 0.5))
                Image(systemName: "xmark").font(.system(size: 7, weight: .heavy)).foregroundColor(.black.opacity(0.55)).opacity(overClose ? 1 : 0)
            }.frame(width: 13, height: 13).padding(6).contentShape(Rectangle())
        }.buttonStyle(.plain).onHover { overClose = $0 }.accessibilityLabel(w("quit"))
    }

    private func note<B: View>(_ text: String, _ color: Color, @ViewBuilder _ buttons: () -> B) -> some View {
        VStack(spacing: 12) {
            Text(text).font(.system(size: 13)).foregroundColor(color).multilineTextAlignment(.center)
                .fixedSize(horizontal: false, vertical: true).frame(maxWidth: 460)
            HStack(spacing: 8) { buttons() }
        }.transition(.opacity)
    }
}

/// No title bar: the paper is the window.
final class Sheet: NSWindow {
    override var canBecomeKey: Bool { true }
    override var canBecomeMain: Bool { true }
    static func make(_ it: Mover) -> Sheet {
        let w = Sheet(contentRect: NSRect(origin: .zero, size: paneSize), styleMask: [.borderless], backing: .buffered, defer: false)
        w.title = "ThunderTalk"
        w.isOpaque = false
        w.backgroundColor = .clear
        w.hasShadow = true
        w.appearance = NSAppearance(named: .aqua)
        w.isReleasedWhenClosed = false
        w.contentView = NSHostingView(rootView: Pane(it: it))
        return w
    }
    func leave() async {
        await NSAnimationContext.runAnimationGroup { c in c.duration = 0.35; self.animator().alphaValue = 0 }
    }
}

// MARK: - Entry

final class Delegate: NSObject, NSApplicationDelegate {
    var begin: @MainActor () -> Void = {}
    @MainActor func applicationDidFinishLaunching(_ n: Notification) { begin() }
    func applicationShouldTerminateAfterLastWindowClosed(_ a: NSApplication) -> Bool { true }
}

@main struct Main {
    @MainActor static func main() {
        let args = CommandLine.arguments
        func value(_ flag: String) -> String? { args.firstIndex(of: flag).flatMap { $0 + 1 < args.count ? args[$0 + 1] : nil } }
        let here = value("--app").map { URL(fileURLWithPath: $0) } ?? Bundle.main.bundleURL
        let into = value("--into").map { URL(fileURLWithPath: $0) }
        let app = NSApplication.shared, delegate = Delegate()
        app.delegate = delegate
        if let icon = value("--icon") { app.applicationIconImage = NSImage(contentsOfFile: icon) }
        app.setActivationPolicy(args.contains("--headless") || value("--render") != nil ? .prohibited : value("--film") != nil ? .accessory : .regular)
        delegate.begin = {
            if args.contains("--headless") {
                Task {
                    let it = Mover(app: here, folder: into ?? FileManager.default.temporaryDirectory)
                    print("image:", it.image ?? "none")
                    if let lock = value("--lock") { busyLock = lock }
                    if let pid = value("--old").flatMap({ pid_t($0) }) { it.old = NSRunningApplication(processIdentifier: pid) }
                    await it.start()
                    print(it.phase == .done ? "installed \(version(it.target)) \(it.done)/\(it.total)" : "\(it.phase)")
                    exit(it.phase == .done ? 0 : 1)
                }
            } else if let folder = value("--render") { Task { await render(folder, here); exit(0) }
            } else if let folder = value("--film") { Task { await film(folder, here, zh: value("--lang") != "en", image: args.contains("--image")); exit(0) }
            } else {
                let w = Sheet.make(Mover(app: here, folder: into))
                w.center()
                w.makeKeyAndOrderFront(nil)
                NSApp.activate(ignoringOtherApps: true)
                DispatchQueue.main.async { w.invalidateShadow() }
            }
        }
        let menu = NSMenu(), item = NSMenuItem(), sub = NSMenu()
        sub.addItem(withTitle: say("quit", isZh), action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        item.submenu = sub
        menu.addItem(item)
        app.mainMenu = menu
        withExtendedLifetime(delegate) { app.run() }
    }
}

// MARK: - Checks: pictures without touching anything

@MainActor func save(_ view: NSView, _ path: String) {
    guard let rep = view.bitmapImageRepForCachingDisplay(in: view.bounds) else { return }
    view.cacheDisplay(in: view.bounds, to: rep)
    try? rep.representation(using: .png, properties: [:])?.write(to: URL(fileURLWithPath: path))
}

@MainActor func render(_ folder: String, _ app: URL) async {
    for zh in [true, false] {
        for (name, phase) in [("1-welcome", Phase.welcome), ("2-copying", .copying), ("3-waiting", .waiting), ("4-failed", .failed("e.copy")), ("5-done", .done)] {
            let it = Mover(app: app, folder: URL(fileURLWithPath: folder), zh: zh)
            it.phase = phase; it.total = 690; it.done = 300; it.fromImage = false
            let view = NSHostingView(rootView: Pane(it: it, shown: true))
            view.frame = NSRect(origin: .zero, size: paneSize)
            let w = NSWindow(contentRect: view.frame, styleMask: [.borderless], backing: .buffered, defer: false)
            w.contentView = view
            view.layoutSubtreeIfNeeded()
            try? await Task.sleep(nanoseconds: 700_000_000)
            save(view, "\(folder)/\(zh ? "zh" : "en")-\(name).png")
        }
    }
}

/// Plays the whole visit with made-up events in a window off screen; the real pointer is not touched.
@MainActor func film(_ folder: String, _ app: URL, zh: Bool, image: Bool) async {
    let it = Mover(app: app, folder: URL(fileURLWithPath: folder), zh: zh)
    it.rehearsal = true; it.fromImage = image
    let w = Sheet.make(it), view = w.contentView!, began = Date()
    w.setFrameOrigin(NSPoint(x: -4000, y: -4000)); w.orderFrontRegardless()
    func pass(_ seconds: Double) async {
        let end = Date().addingTimeInterval(seconds)
        while Date() < end {
            save(view, String(format: "%@/f%05d.png", folder, Int(Date().timeIntervalSince(began) * 1000)))
            try? await Task.sleep(nanoseconds: 12_000_000)
        }
    }
    func mouse(_ type: NSEvent.EventType, _ x: Double, _ y: Double) {
        if let e = NSEvent.mouseEvent(with: type, location: NSPoint(x: x, y: paneSize.height - y), modifierFlags: [], timestamp: ProcessInfo.processInfo.systemUptime,
                                      windowNumber: w.windowNumber, context: nil, eventNumber: 0, clickCount: 1, pressure: 1) { w.sendEvent(e) }
    }
    func pull(to x: Double, _ y: Double) async {
        mouse(.leftMouseDown, iconHome.x, iconHome.y)
        for i in 1...12 { let t = Double(i) / 12; mouse(.leftMouseDragged, iconHome.x + (x - iconHome.x) * t, iconHome.y + (y - iconHome.y) * t); await pass(0.03) }
        await pass(0.15); mouse(.leftMouseUp, x, y)
    }
    if image { await pass(2.2) } else {
        await pass(0.8)
        await pull(to: 300, 300); await pass(0.7)         // let go too early: it comes back
        print("early:", it.phase)
        await pull(to: 500, 240); await pass(0.9)
    }
    print("dropped:", it.phase)
    it.total = 690; it.phase = .copying
    for i in 1...16 { it.done = Int64(i) * 690 / 16; await pass(0.1) }
    it.phase = .checking; await pass(0.6)
    it.phase = .done; await pass(1.3)
}
