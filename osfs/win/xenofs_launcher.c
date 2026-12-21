// xenofs_launcher.c - run a program with xenofs.dll injected (CreateRemoteThread + LoadLibraryW).
// Usage: xenofs.exe <program> [args...]
#include <windows.h>
#include <stdio.h>
#include <wchar.h>

int main(void)
{
    // child command line = everything after our own exe token (quoting preserved)
    wchar_t *cmd = GetCommandLineW();
    int inq = 0;
    while (*cmd) { if (*cmd == L'"') inq = !inq; else if (*cmd == L' ' && !inq) break; cmd++; }
    while (*cmd == L' ') cmd++;
    if (!*cmd) { fwprintf(stderr, L"usage: xenofs.exe <program> [args...]\n"); return 2; }

    wchar_t self[MAX_PATH], dll[MAX_PATH];
    DWORD self_len = GetModuleFileNameW(NULL, self, MAX_PATH);
    if (!self_len || self_len >= MAX_PATH) return 2;
    wchar_t *slash = wcsrchr(self, L'\\'); if (!slash) return 2;
    size_t dir_len = (size_t)(slash - self) + 1;
    static const wchar_t dll_name[] = L"xenofs.dll";
    size_t name_len = (sizeof(dll_name) / sizeof(wchar_t)); /* includes NUL */
    if (dir_len + name_len > MAX_PATH) return 2;
    wmemcpy(dll, self, dir_len);
    wmemcpy(dll + dir_len, dll_name, name_len);
    if (GetFileAttributesW(dll) == INVALID_FILE_ATTRIBUTES) { fwprintf(stderr, L"xenofs.dll not found next to the launcher\n"); return 2; }

    STARTUPINFOW si = { sizeof(si) }; PROCESS_INFORMATION pi;
    if (!CreateProcessW(NULL, cmd, NULL, NULL, FALSE, CREATE_SUSPENDED, NULL, NULL, &si, &pi)) {
        fwprintf(stderr, L"CreateProcess failed (%lu)\n", GetLastError()); return 2;
    }

    SIZE_T len = (wcslen(dll) + 1) * sizeof(wchar_t);
    void *mem = VirtualAllocEx(pi.hProcess, NULL, len, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    BOOL ok = mem && WriteProcessMemory(pi.hProcess, mem, dll, len, NULL);
    HANDLE th = ok ? CreateRemoteThread(pi.hProcess, NULL, 0, (LPTHREAD_START_ROUTINE)GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "LoadLibraryW"), mem, 0, NULL) : NULL;
    DWORD exit_mod = 0;
    if (th) {
        DWORD wait_rc = WaitForSingleObject(th, 30000);
        if (wait_rc == WAIT_OBJECT_0) GetExitCodeThread(th, &exit_mod);
        CloseHandle(th);
        if (mem && wait_rc == WAIT_OBJECT_0) VirtualFreeEx(pi.hProcess, mem, 0, MEM_RELEASE);
    } else if (mem) {
        VirtualFreeEx(pi.hProcess, mem, 0, MEM_RELEASE);
    }
    if (!th || !exit_mod) { TerminateProcess(pi.hProcess, 2); CloseHandle(pi.hThread); CloseHandle(pi.hProcess); fwprintf(stderr, L"injection failed\n"); return 2; }
    ResumeThread(pi.hThread);
    CloseHandle(pi.hThread);
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD rc = 0; GetExitCodeProcess(pi.hProcess, &rc);
    CloseHandle(pi.hProcess);
    return (int)rc;
}
