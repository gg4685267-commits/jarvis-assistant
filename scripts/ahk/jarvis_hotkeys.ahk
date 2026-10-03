#Requires AutoHotkey v2.0
#SingleInstance Force
Persistent

/*
    JARVIS hotkeys - the keyboard half of the assistant.

    Every hotkey here does one thing: it *asks* JARVIS, by POSTing a request to
    the runtime's loopback endpoint (src/jarvis/ui/server.py, /api/command).
    It never runs anything itself. The request goes through the same fast path,
    planner and permission gate as a spoken one, so a hotkey gains no authority
    the voice does not have - and anything that would send a message or touch
    files still stops for confirmation.

    The island at the top of the screen shows each request as it runs.

    Run:   "C:\Program Files\AutoHotkey\v2\AutoHotkey64.exe" scripts\ahk\jarvis_hotkeys.ahk
    Needs: JARVIS running (python -m jarvis.main), which serves 127.0.0.1:8787.

        Ctrl+Alt+Space   ask JARVIS anything (type it)
        Ctrl+Alt+S       search the selected text on YouTube
        Ctrl+Alt+Y       open YouTube
        Ctrl+Alt+W       open WhatsApp
        Ctrl+Alt+R       what's on my screen
        Ctrl+Alt+T       how's the task going
*/

JarvisApi := EnvGet("JARVIS_API")
if (JarvisApi = "")
    JarvisApi := "http://127.0.0.1:8787"

Pending := []

A_IconTip := "JARVIS hotkeys"
A_TrayMenu.Insert("1&", "JARVIS hotkeys...", (*) => ShowHelp())
A_TrayMenu.Insert("2&")

^!Space:: {
    ib := InputBox("Ask JARVIS anything:", "JARVIS", "w440 h110")
    if (ib.Result = "OK" && Trim(ib.Value) != "")
        AskJarvis(Trim(ib.Value), "Ctrl+Alt+Space")
}

^!s:: {
    selection := CopySelection()
    if (selection = "") {
        TrayTip("Select some text first.", "JARVIS")
        return
    }
    AskJarvis("search " selection " on youtube", "Ctrl+Alt+S")
}

^!y:: AskJarvis("open youtube.com", "Ctrl+Alt+Y")
^!w:: AskJarvis("open whatsapp", "Ctrl+Alt+W")
^!r:: AskJarvis("what's on my screen", "Ctrl+Alt+R")
^!t:: AskJarvis("how's the task going", "Ctrl+Alt+T")

; ---------------------------------------------------------------------------

/*
    POST one request without freezing the keyboard: WinHttp in async mode, then
    a 50 ms timer collects the answer. A synchronous call would block this
    script's only thread - and with it every hotkey - for as long as the task
    takes to run.
*/
AskJarvis(text, label) {
    global Pending, JarvisApi
    req := ComObject("WinHttp.WinHttpRequest.5.1")
    try {
        req.Open("POST", JarvisApi "/api/command", true)
        ; charset=utf-8 makes WinHttp encode the body as UTF-8, so Hindi survives.
        req.SetRequestHeader("Content-Type", "application/json; charset=utf-8")
        req.SetRequestHeader("X-Jarvis-Client", "ahk")
        req.Send('{"text":"' JsonEscape(text) '","label":"' JsonEscape(label) '"}')
    } catch as e {
        TrayTip("Could not reach JARVIS: " e.Message, "JARVIS", "Iconx")
        return
    }
    Pending.Push({req: req, label: label, started: A_TickCount})
    SetTimer(CollectReplies, 50)
}

CollectReplies() {
    global Pending
    i := Pending.Length
    while (i >= 1) {
        p := Pending[i]
        try {
            finished := p.req.WaitForResponse(0)
        } catch {
            Pending.RemoveAt(i)
            TrayTip("JARVIS is not running (nothing on " JarvisApi ").", "JARVIS", "Iconx")
            i--
            continue
        }
        if (finished) {
            Pending.RemoveAt(i)
            if (p.req.Status != 200)
                TrayTip(p.label ": " ErrorText(p.req), "JARVIS", "Iconx")
        } else if (A_TickCount - p.started > 120000) {
            p.req.Abort()
            Pending.RemoveAt(i)
        }
        i--
    }
    if (Pending.Length = 0)
        SetTimer(CollectReplies, 0)
}

ErrorText(req) {
    body := req.ResponseText
    if RegExMatch(body, '"error"\s*:\s*"([^"]*)"', &m)
        return m[1]
    return "HTTP " req.Status
}

/*
    The selected text, without losing what was on the clipboard. Trimmed to one
    line and 80 characters: it becomes a search query, not a document.
*/
CopySelection() {
    saved := ClipboardAll()
    A_Clipboard := ""
    Send("^c")
    if !ClipWait(0.5) {
        A_Clipboard := saved
        return ""
    }
    text := A_Clipboard
    A_Clipboard := saved
    text := Trim(RegExReplace(text, "\s+", " "))
    return SubStr(text, 1, 80)
}

JsonEscape(s) {
    s := StrReplace(s, "\", "\\")
    s := StrReplace(s, '"', '\"')
    out := ""
    Loop Parse, s {
        code := Ord(A_LoopField)
        out .= code < 0x20 ? Format("\u{:04x}", code) : A_LoopField
    }
    return out
}

ShowHelp() {
    MsgBox(
        "Ctrl+Alt+Space`task JARVIS anything`n"
        "Ctrl+Alt+S`tsearch the selected text on YouTube`n"
        "Ctrl+Alt+Y`topen YouTube`n"
        "Ctrl+Alt+W`topen WhatsApp`n"
        "Ctrl+Alt+R`twhat's on my screen`n"
        "Ctrl+Alt+T`thow's the task going`n`n"
        "Requests go to " JarvisApi " and run under JARVIS's permission gate.",
        "JARVIS hotkeys"
    )
}
