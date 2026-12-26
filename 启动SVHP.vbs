Option Explicit
Dim fso, root, pyw, sh
Set fso = CreateObject("Scripting.FileSystemObject")
root = fso.GetParentFolderName(WScript.ScriptFullName)
pyw = root & "\.venv\Scripts\pythonw.exe"
If Not fso.FileExists(pyw) Then
    MsgBox "Python virtual environment not found: " & pyw, 16, "SVHP"
    WScript.Quit 1
End If
Set sh = CreateObject("WScript.Shell")
sh.CurrentDirectory = root
sh.Run """" & pyw & """ -X utf8 -m svhp gui", 0, False
