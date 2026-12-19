"""Record NTFS allocated bytes for the exact physical IDs present in the immutable plan."""
from ctypes import WinDLL, Structure, byref, c_longlong, c_ubyte, c_ulong, get_last_error, sizeof, WinError
from ctypes import wintypes
import json
import msvcrt
from pathlib import Path

from w01_inventory import HERE, REPORT, digest, exact_local, read, require, stamp


class Standard(Structure):
    _fields_ = [("allocation", c_longlong), ("end_of_file", c_longlong), ("nlinks", c_ulong),
                ("delete_pending", c_ubyte), ("directory", c_ubyte)]


def allocated(group):
    path = exact_local(group["paths"][0])
    info = Standard()
    api = WinDLL("kernel32", use_last_error=True).GetFileInformationByHandleEx
    api.argtypes = [wintypes.HANDLE, wintypes.INT, wintypes.LPVOID, wintypes.DWORD]
    api.restype = wintypes.BOOL
    with path.open("rb") as stream:
        if not api(msvcrt.get_osfhandle(stream.fileno()), 1, byref(info), sizeof(info)):
            raise WinError(get_last_error())
        require(stamp(path)["id"] == group["ntfs_id"] and group["size"] == info.end_of_file and
                info.nlinks == len(group["paths"]) and not info.delete_pending and not info.directory,
                f"Physical allocation changed for {path}")
    return int(info.allocation)


if __name__ == "__main__":
    groups = read(REPORT)["candidate_file_groups"]
    checked = [dict(case=g["case"], member=g["member"], ntfs_id=g["ntfs_id"], hard_links=len(g["paths"]),
                    bytes=g["size"], allocated_bytes=allocated(g)) for g in groups]
    require(len(checked) == len({row["ntfs_id"] for row in checked}), "Duplicate physical identity")
    result = dict(snapshot_sha256=digest(REPORT), method="NTFS GetFileInformationByHandleEx(FileStandardInfo)", files=checked,
                  legacy33_allocated_bytes=sum(r["allocated_bytes"] for r in checked if r["case"] != "speed_1p73"),
                  speed_1p73_allocated_bytes=sum(r["allocated_bytes"] for r in checked if r["case"] == "speed_1p73"),
                  total_allocated_bytes=sum(r["allocated_bytes"] for r in checked))
    output = HERE / "cleanup_allocation.json"
    with output.open("x", encoding="utf8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(result["total_allocated_bytes"], output)
