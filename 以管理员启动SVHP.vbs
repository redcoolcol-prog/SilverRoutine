Option Explicit
Dim fso, root, pyw, app
Set fso = CreateObject("Scripting.FileSystemObject")
root = fso.GetParentFolderName(WScript.ScriptFullName)
pyw = root & "\.venv\Scripts\pythonw.exe"
If Not fso.FileExists(pyw) Then
    MsgBox "Python virtual environment not found: " & pyw, 16, "SVHP"
    WScript.Quit 1
End If
Set app = CreateObject("Shell.Application")
app.ShellExecute pyw, "-X utf8 -m svhp gui", root, "runas", 0
