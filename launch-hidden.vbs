Set fso = CreateObject("Scripting.FileSystemObject")
Set sh = CreateObject("Wscript.Shell")
root = fso.GetParentFolderName(WScript.ScriptFullName)
sh.CurrentDirectory = root
sh.Environment("Process")("COQUI_TOS_AGREED") = "1"
sh.Environment("Process")("PYTHONUNBUFFERED") = "1"
sh.Environment("Process")("NO_BROWSER") = "1"
pyw = root & "\venv\Scripts\pythonw.exe"
If Not fso.FileExists(pyw) Then
  MsgBox "Phantom Voices is not set up yet." & vbCrLf & vbCrLf & _
         "Double-click run.bat first (it creates the environment and may install pywebview).", _
         16, "Phantom Voices"
  WScript.Quit 1
End If
' 0 = hidden window; pythonw has no console anyway
sh.Run """" & pyw & """ """ & root & "\launcher.py""", 0, False
