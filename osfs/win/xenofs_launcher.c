// xenofs_launcher.c - run a program with xenofs.dll injected (CreateRemoteThread + LoadLibraryW).
// Usage: xenofs.exe <program> [args...]
#include <windows.h>
#include <stdio.h>

int main(void)
{
    // child command line = everything after our own exe token (quoting preserved)
    wchar_t *cmd = GetCommandLineW();
    int inq = 0;
    while (*cmd) { if (*cmd == L'"') inq = !inq; else if (*cmd == L' ' && !inq) break; cmd++; }
    while (*cmd == L' ') cmd++;
    if (!*cmd) { fwprintf(stderr, L"usage: xenofs.exe <program> [args...]\n"); return 2; }

    wchar_t self[MAX_PATH], dll[MAX_PATH];
    if (!GetModuleFileNameW(NULL, self, MAX_PATH)) return 2;
    wcscpy(dll, self);
    wchar_t *slash = wcsrchr(dll, L'\\'); if (!slash) return 2;
    wcscpy(slash + 1, L"xenofs.dll");
    if (GetFileAttributesW(dll) == INVALID_FILE_ATTRIBUTES) { fwprintf(stderr, L"xenofs.dll not found next to the launcher\n"); return 2; }

    STARTUPINFOW si = { sizeof(si) }; PROCESS_INFORMATION pi;
    if (!CreateProcessW(NULL, cmd, NULL, NULL, FALSE, CREATE_SUSPENDED, NULL, NULL, &si, &pi)) {
        fwprintf(stderr, L"CreateProcess failed (%lu)\n", GetLastError()); return 2;
    }

    SIZE_T len = (wcslen(dll) + 1) * sizeof(wchar_t);
    void *mem = VirtualAllocEx(pi.hProcess, NULL, len, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    BOOL ok = mem && WriteProcessMemory(pi.hProcess, mem, dll, len, NULL);
    HANDLE th = ok ? CreateRemoteThread(pi.hProcess, NULL, 0, (LPTHREAD_START_ROUTINE)GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "LoadLibraryW"), mem, 0, NULL) : NULL;
    if (th) { WaitForSingleObject(th, 30000); CloseHandle(th); }
    if (!th) { TerminateProcess(pi.hProcess, 2); CloseHandle(pi.hThread); CloseHandle(pi.hProcess); fwprintf(stderr, L"injection failed\n"); return 2; }
    ResumeThread(pi.hThread);
    CloseHandle(pi.hThread);
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD rc = 0; GetExitCodeProcess(pi.hProcess, &rc);
    CloseHandle(pi.hProcess);
    return (int)rc;
}
