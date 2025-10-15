import os
import time
import zoneinfo
from pathlib import Path


# 时区设置
LOCAL_TIMEZONE = "Asia/Shanghai"
if not os.getenv("TZ") or os.getenv("TZ") not in zoneinfo.available_timezones():
    os.environ["TZ"] = LOCAL_TIMEZONE
    import sys
    if sys.platform == "win32":
        import pytz
        pytz.timezone(LOCAL_TIMEZONE)
    else:
        time.tzset()  
    #! Changing the TZ environment variable without calling tzset may change the local timezone 
    #!   used by methods such as localtime, but this behaviour should not be relied on.
LOCAL_ZONEINFO = zoneinfo.ZoneInfo(LOCAL_TIMEZONE)

# 项目路径设置
PROJECT_ROOT_PATH = Path(__file__).parents[2].absolute()
PROJECT_ROOT = PROJECT_ROOT_PATH.__str__()
HOME_PATH = Path('~').expanduser()
LOCAL_PATH = HOME_PATH / ".local"

# 项目环境设置
PROJECT_ENV = os.getenv("PROJECT_ENV", "default")


__all__ = [
    "LOCAL_ZONEINFO",
    "PROJECT_ROOT_PATH",
    "PROJECT_ROOT",
    "HOME_PATH",
    "LOCAL_PATH",
]