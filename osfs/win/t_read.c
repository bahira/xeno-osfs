// t_read.c - controlled target: load xenofs.dll, then open a file through CreateFileW.
#include <windows.h>
#include <stdio.h>
int main(int argc, char **argv)
{
    LoadLibraryA("xenofs.dll");
    const char *p = argc > 1 ? argv[1] : "_t\\plain.txt";
    HANDLE h = CreateFileA(p, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, 0, NULL);
    if (h == INVALID_HANDLE_VALUE) { printf("open failed %lu\n", GetLastError()); return 1; }
    char buf[256]; DWORD rd = 0; ReadFile(h, buf, sizeof(buf) - 1, &rd, NULL); buf[rd] = 0;
    printf("read %lu: %s\n", rd, buf);
    CloseHandle(h);
    return 0;
}
