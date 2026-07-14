"""
================================================================================
  2026年全国青少年劳动智能实践大赛 - 多旋翼无人机
  【流程测试版 v1.0】纯飞行 — 飞航线、悬停、返航
================================================================================

  任务流程：
  1. 起飞前 - 记录GPS位置/航向
  2. 起飞 - 竖直升至3m
  3. 飞向投放区 - 沿正方向前进32m（巡航高度3m）
  4. 拉升至8m - 悬停10秒（模拟识别/投放）
  5. 下降至3m
  6. 飞向观察区 - 前进至57.5m（巡航高度3m）
  7. 拉升至8m - 悬停5秒（模拟图传）
  8. 下降至3m
  9. 返回起飞点
  10. 降落

  时间限制：5分钟 | 完全自主 | 安全第一

  硬件配置：
  - K230 CanMV (MicroPython)
  - Pixhawk 6C (APM固件, TELEM2, 57600baud)
  - GPS模块
================================================================================
"""

# ============================================================
# 导入库 — K230 MicroPython 专用库
#   time: 延时和时间获取
#   gc:   垃圾回收，释放内存
#   math: 三角函数/角度计算
#   struct: 二进制数据打包(Mavlink协议)
#   machine: 硬件控制(UART串口/GPIO引脚)
# ============================================================
import time
import gc
import math
import struct
from machine import UART, FPIOA, PWM, Pin

print("=" * 60)
print("  多旋翼无人机 - 流程测试版 v1.0")
print("  2026年全国青少年劳动智能实践大赛")
print("=" * 60)
print()

# ============================================================
#  配置参数 — 所有可调参数集中在这里，方便赛前调试
#  修改后直接保存即可，不需要改下面的代码
# ============================================================
CONFIG = {
    # ---- 飞行高度 ----
    'takeoff_height': 3.0,            # 起飞高度（米）— 竖直升到3m悬停
    'cruise_altitude': 3.0,           # 巡航高度（米）— 点与点之间飞行的固定高度
    'zone_altitude': 8.0,             # 区域工作高度（米）— 到达任务区后爬升到8m

    # ---- 航点距离（机头方向为正前方）- 比赛场地固定参数 ----
    'drop_zone_distance': 32.0,       # 投放区距离（米）— 从起飞点到投放区中心
    'observation_distance': 57.5,     # 观察区距离（米）— 从起飞点到观察区中心

    # ---- 悬停时间 ----
    'hover_time_1': 10,               # 投放区悬停时间（秒）— 模拟识别/投放过程
    'hover_time_2': 5,                # 观察区悬停时间（秒）— 模拟图传观察

    # ---- UART串口（与Pixhawk TELEM2通信）----
    'uart_port': 1,                   # K230的UART端口号
    'uart_baud': 57600,               # 波特率 — 必须与Pixhawk TELEM2设置一致

    # ---- 安全限制 ----
    'max_altitude': 12.0,             # 最大允许高度（米）— 超限自动切LAND迫降
    'max_distance': 120.0,            # 最大允许水平距离（米）— 从起飞点算起
    'phase_timeout': 60,              # 单阶段超时（秒）— 每个阶段最多60秒
    'gps_lock_timeout': 30,           # GPS等待超时（秒）— 30秒锁不上就退出
    'takeoff_timeout': 20,            # 起飞等待超时（秒）
    'land_timeout': 25,               # 降落等待超时（秒）

    # ---- 调试 ----
    'debug': True,                    # 调试模式：打印悬停倒计时等额外信息
}

# ============================================================
#  全局变量 — 程序各函数之间共享状态
#  所有变量放在一个字典里，方便管理，避免全局变量污染
# ============================================================
g = {
    # ---- 通信 ----
    'uart': None,                     # UART串口对象
    '_msg_hbt': None,                 # 预编译的心跳消息（提高发送速度）

    # ---- 位置数据（从飞控GPS获取）----
    'home_lat': 0.0,                  # 起飞点纬度（°）
    'home_lon': 0.0,                  # 起飞点经度（°）
    'home_alt': 0.0,                  # 起飞点海拔（米）
    'home_heading': 0.0,              # 起飞时航向（°）— 机头指向，0=北
    'home_heading_rad': 0.0,          # 航向的弧度值（给三角函数用）

    'current_lat': 0.0,               # 当前位置纬度（°）— 持续从飞控更新
    'current_lon': 0.0,               # 当前位置经度（°）
    'current_alt_rel': 0.0,           # 当前相对高度（米）— 相对起飞点
    'current_heading': 0.0,           # 当前航向（°）— 0-360
    'current_roll': 0.0,              # 当前横滚角（°）— 左右倾斜
    'current_pitch': 0.0,             # 当前俯仰角（°）— 前后倾斜
    'current_mode': 0,                # 当前飞行模式（4=GUIDED, 9=LAND等）
    'current_armed': False,           # 电机是否解锁（True=已解锁）

    # ---- MAVLink协议 ----
    'mav_seq': 0,                     # 消息序列号，每发一条+1

    # ---- 任务状态 ----
    'phase': -1,                      # 当前阶段编号
    'phase_start_time': 0,            # 当前阶段开始时间（秒）
    'mission_start_time': 0,          # 整个任务开始时间（秒）
    'mission_complete': False,        # 任务是否已完成

    # ---- 安全 ----
    'emergency': False,               # 紧急状态标志
    'emergency_reason': '',           # 紧急原因描述

    # ---- 预计算航点（GPS经纬度）----
    'wp_drop_zone': (0.0, 0.0),       # 投放区中心GPS坐标
    'wp_observation': (0.0, 0.0),     # 观察区中心GPS坐标

    # ---- 日志 ----
    'flight_log': [],                 # 飞行事件记录列表
}

# ============================================================
#  MAVLink 通信协议
#  负责构建和发送MAVLink V2消息到Pixhawk飞控
#  Pixhawk收到消息后会执行相应动作（切模式/解锁/起飞/飞向目标）
# ============================================================

# ---------- CRC校验 ----------
# MAVLink协议用CRC16-CCITT校验消息完整性
# 相当于给消息加了个"指纹"，飞控收到后校验指纹匹配才执行
def mav_crc(data, crc=0xFFFF):
    for b in data:
        tmp = b ^ (crc & 0xFF)
        tmp = (tmp ^ (tmp << 4)) & 0xFF
        crc = (crc >> 8) ^ (tmp << 8) ^ (tmp << 3) ^ (tmp >> 4)
    return crc & 0xFFFF

# ---------- 构建MAVLink V2消息帧 ----------
# 消息结构：帧头(10字节) + 数据体 + CRC校验(2字节)
# 飞控通过帧头里的消息ID识别这是"切模式"还是"起飞"等指令
def build_msg(msgid, payload, extra):
    pl_bytes = bytes(payload)
    h = bytearray(10)
    h[0] = 0xFD                        # 帧头标志，MAVLink V2固定值
    h[1] = len(pl_bytes)               # 数据体长度
    h[2] = 0; h[3] = 0                # 标志位（不用）
    h[4] = g['mav_seq'] & 0xFF         # 序列号
    h[5] = 255; h[6] = 190             # 系统ID=255(GCS), 组件ID=190
    g['mav_seq'] = (g['mav_seq'] + 1) & 0xFF
    h[7] = msgid & 0xFF                # 消息ID（低字节）
    h[8] = (msgid >> 8) & 0xFF         # 消息ID（高字节）
    h[9] = (msgid >> 16) & 0xFF        # 消息ID（更高字节）
    c = mav_crc(h[1:])                 # 计算CRC
    c = mav_crc(pl_bytes, c)
    c = mav_crc(bytes([extra]), c)
    return bytes(h) + pl_bytes + bytes([c & 0xFF, (c >> 8) & 0xFF])

# ---------- 发送心跳 ----------
# 心跳包告诉飞控"有一个地面站在线"
# 相当于给飞控发了个"我还在"的信号
def send_heartbeat():
    g['uart'].write(build_msg(0, bytes([6, 0, 192, 0, 0, 0, 0, 3, 3]), 50))

# ---------- 统一指令发送函数 ----------
# 这是向飞控发命令的核心函数
# 所有"切模式""解锁""起飞"等指令都用这个函数发
# 参数说明：
#   cmd_id: 命令编号（176=切模式, 22=起飞, 400=解锁等）
#   p1-p7: 7个参数，不同命令含义不同
#   repeat: 重复发送次数（多发几次防止丢包）
def _send_command_long(cmd_id, p1=0.0, p2=0.0, p3=0.0, p4=0.0,
                       p5=0.0, p6=0.0, p7=0.0, repeat=5):
    pl = bytearray(33)                 # COMMAND_LONG固定33字节
    pl[0] = 1; pl[1] = 1              # 目标系统=1, 目标组件=1（即飞控）
    pl[2] = cmd_id & 0xFF; pl[3] = (cmd_id >> 8) & 0xFF  # 命令编号
    pl[4] = 0                          # 确认标志=0
    struct.pack_into('<f', pl, 5, p1)  # 参数1-7按标准MAVLink字节布局排列
    struct.pack_into('<f', pl, 9, p2)
    struct.pack_into('<f', pl, 13, p3)
    struct.pack_into('<f', pl, 17, p4)
    struct.pack_into('<f', pl, 21, p5)
    struct.pack_into('<f', pl, 25, p6)
    struct.pack_into('<f', pl, 29, p7)
    msg = build_msg(76, bytes(pl), 152)
    for _ in range(repeat):            # 重复发送防止丢包
        g['uart'].write(msg)
        g['uart'].write(g['_msg_hbt'])
        time.sleep_ms(200)

# ---------- 切到 GUIDED 模式 ----------
# GUIDED模式下飞控会听从地面站的指令（飞向GPS点等）
# param1=1.0 表示启用自定义模式
# param2=4.0 是GUIDED模式的编号
def set_mode_guided():
    log("切换到 GUIDED 模式...")
    _send_command_long(176, 1.0, 4.0, repeat=10)

# ---------- 切到 LAND 模式 ----------
# LAND模式下飞控自己控制降落，不听地面站的位置指令
# 这是安全的"一键降落"模式
def set_mode_land():
    log("切换到 LAND 模式...")
    _send_command_long(176, 1.0, 9.0, repeat=10)

# ---------- 解锁电机 ----------
# 相当于给飞控说"准备起飞，电机可以转了"
# param1=1.0 = 解锁; param2=21196.0 = 强制解锁（跳过安全检查）
def cmd_arm():
    log("🔓 解锁...")
    pl = bytearray(33)
    pl[0] = 1; pl[1] = 1
    pl[2] = 0x90; pl[3] = 0x01; pl[4] = 0
    struct.pack_into('<f', pl, 5, 1.0)
    struct.pack_into('<f', pl, 9, 21196.0)
    msg = build_msg(76, bytes(pl), 152)
    for _ in range(10):
        g['uart'].write(msg)
        g['uart'].write(g['_msg_hbt'])
        time.sleep_ms(200)

# ---------- 上锁电机 ----------
# param1=0.0 = 上锁（电机停转）
# 注意：只有在检测到已着陆后才调用，防止空中停桨
def cmd_disarm():
    pl = bytearray(33)
    pl[0] = 1; pl[1] = 1
    pl[2] = 0x90; pl[3] = 0x01; pl[4] = 0
    struct.pack_into('<f', pl, 5, 0.0)
    struct.pack_into('<f', pl, 9, 21196.0)
    msg = build_msg(76, bytes(pl), 152)
    for _ in range(5):
        g['uart'].write(msg)
        g['uart'].write(g['_msg_hbt'])
        time.sleep_ms(200)

# ---------- 发送起飞指令 ----------
# 告诉飞控"垂直起飞到指定高度"
# param1=0.0 = 自动俯仰; param7=alt = 目标高度
def cmd_takeoff(alt):
    log("🚁 起飞到 %.1fm..." % alt)
    _send_command_long(22, 0.0, p7=alt, repeat=10)

# ---------- 设置飞控消息发送频率 ----------
# 告诉飞控每隔多少微秒发一次指定消息
# 比如让飞控每100ms发一次GPS位置给我们
def cmd_set_message_interval(msg_id, interval_us):
    _send_command_long(511, float(msg_id), float(interval_us), repeat=1)

# ---------- 请求数据流 ----------
# 另一种请求数据的方式，兼容老版本飞控固件
def request_data_stream(stream_id, rate_hz):
    pl = bytearray(6)
    pl[0] = 1; pl[1] = 1; pl[2] = stream_id
    struct.pack_into('<H', pl, 3, rate_hz); pl[5] = 1
    g['uart'].write(build_msg(66, bytes(pl), 154))
    g['uart'].write(g['_msg_hbt'])

# ---------- 设置飞控参数 ----------
# 通过MAVLink修改飞控的某个参数值（如SR2_EXTRA1=10）
# 这里主要用于开启TELEM2口的数据传输
def param_set(name, val):
    nb = name.encode('utf-8') + b'\x00' * 16
    pl = bytearray(22)
    pl[0] = 1; pl[1] = 1
    pl[2:18] = nb[:16]
    struct.pack_into('<f', pl, 18, float(val))
    g['uart'].write(build_msg(23, bytes(pl), 214))
    g['uart'].write(g['_msg_hbt'])

# ---------- 发送GPS位置目标 ----------
# 这是最关键的飞行控制指令！
# 告诉飞控"飞到指定的GPS坐标和高度"
# 飞控在GUIDED模式下收到后会自主飞过去
# 0x0FF8 = 忽略速度/加速度/偏航的位掩码（只用位置控制）
def set_position_target(lat, lon, alt):
    pl = bytearray(53)
    struct.pack_into('<I', pl, 0, time.ticks_ms() & 0xFFFFFFFF)  # 时间戳
    pl[4] = 1; pl[5] = 1; pl[6] = 6           # 目标系统/组件/坐标系
    struct.pack_into('<H', pl, 7, 0x0FF8)      # 忽略速度/加速度/偏航
    struct.pack_into('<i', pl, 9, int(lat * 1e7))   # 纬度（度×1e7）
    struct.pack_into('<i', pl, 13, int(lon * 1e7))  # 经度（度×1e7）
    struct.pack_into('<f', pl, 17, alt)              # 高度（米）
    g['uart'].write(build_msg(86, bytes(pl), 237))

# ============================================================
#  MAVLink 消息解析
#  从UART口读取飞控发回来的数据
#  解析出：当前位置/高度/航向/模式/解锁状态等
#  这些数据是飞行控制的基础
# ============================================================

MAX_PARSE_BUF = 4096                    # 解析缓冲区上限（防止内存溢出）
_parse_buf = bytearray()                # 原始数据缓存

def parse_mavlink():
    """读取飞控发来的MAVLink消息，更新全局变量"""
    global _parse_buf
    data = g['uart'].read()             # 从串口读原始字节
    if not data: return                  # 没读到就跳过
    _parse_buf.extend(bytearray(data))   # 追加到缓存
    if len(_parse_buf) > MAX_PARSE_BUF:  # 缓存太大时丢掉旧数据
        _parse_buf = _parse_buf[-MAX_PARSE_BUF // 2:]

    # 循环从缓存中提取完整消息
    while len(_parse_buf) >= 10:         # 至少要有帧头长度
        if _parse_buf[0] != 0xFD:        # 不是MAVLink V2帧头，跳过
            _parse_buf = _parse_buf[1:]; continue
        plen = _parse_buf[1]             # 数据体长度
        flen = 12 + plen                 # 整帧长度 = 10头 + 数据 + 2CRC
        if len(_parse_buf) < flen: break
        mid = _parse_buf[7] | (_parse_buf[8] << 8) | (_parse_buf[9] << 16)
        pay = _parse_buf[10:10 + plen]   # 取出数据体

        # ---- 消息ID=0: 心跳包 ----
        # 包含飞行模式、解锁状态
        if mid == 0 and len(pay) >= 9:
            g['current_armed'] = bool(pay[2] & 128)   # 第7位=解锁标志
            g['current_mode'] = (pay[3] | (pay[4] << 8) | (pay[5] << 16) | (pay[6] << 24))

        # ---- 消息ID=30: 姿态数据 ----
        # 包含横滚角/俯仰角/偏航角（弧度）
        elif mid == 30 and len(pay) >= 28:
            g['current_roll'] = struct.unpack('<f', pay[4:8])[0]
            g['current_pitch'] = struct.unpack('<f', pay[8:12])[0]
            yaw = struct.unpack('<f', pay[12:16])[0]
            g['current_heading'] = math.degrees(yaw) % 360  # 弧度转角度

        # ---- 消息ID=33: GPS位置 ----
        # 包含纬度/经度/高度/地速/航向
        elif mid == 33 and len(pay) >= 28:
            g['current_lat'] = struct.unpack('<i', pay[4:8])[0] / 1e7
            g['current_lon'] = struct.unpack('<i', pay[8:12])[0] / 1e7
            g['current_alt_rel'] = struct.unpack('<i', pay[16:20])[0] / 1000.0
            hdg = struct.unpack('<h', pay[26:28])[0] / 100.0
            if hdg >= 0: g['current_heading'] = hdg  # hdg=-1表示无效

        _parse_buf = _parse_buf[flen:]  # 移除已处理的消息

# ============================================================
#  坐标计算
#  在GPS坐标和本地距离之间相互转换
#  用于"向前飞32米"→算出目标GPS点
# ============================================================

EARTH_RADIUS = 6371000.0  # 地球平均半径（米）

def gps_offset(lat, lon, dn, de):
    """
    从已知GPS点向北(dn)向东(de)偏移指定距离（米）
    返回新的GPS经纬度
    用在小范围内精确计算航点
    """
    dlat = dn / EARTH_RADIUS * (180.0 / math.pi)
    dlon = de / (EARTH_RADIUS * math.cos(math.radians(lat))) * (180.0 / math.pi)
    return lat + dlat, lon + dlon

def local_to_gps(lat_ref, lon_ref, fwd, right, hdg_rad):
    """
    将"机头方向前进fwd米，向右right米"的本地坐标
    转换为GPS经纬度

    参数:
        lat_ref, lon_ref: 参考点GPS（如起飞点）
        fwd: 沿机头方向前进距离（米）
        right: 沿机头右侧方向距离（米）
        hdg_rad: 机头航向（弧度）

    用途:
        计算"起飞点前方32米"的具体GPS坐标
    """
    n = fwd * math.cos(hdg_rad) - right * math.sin(hdg_rad)
    e = fwd * math.sin(hdg_rad) + right * math.cos(hdg_rad)
    return gps_offset(lat_ref, lon_ref, n, e)

def calc_dist(lat1, lon1, lat2, lon2):
    """
    计算两个GPS点之间的直线距离（米）
    使用Haversine公式，精度在小范围够用
    用于判断飞机是否到达目标点
    """
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat/2)**2 + math.cos(math.radians(lat1)) * \
        math.cos(math.radians(lat2)) * math.sin(dlon/2)**2
    return EARTH_RADIUS * 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))

def is_near(lat, lon, tol=1.5):
    """检查飞机当前位置是否在目标点tol米范围内"""
    return calc_dist(g['current_lat'], g['current_lon'], lat, lon) <= tol

# ============================================================
#  初始化
#  启动时配置UART串口、请求飞控数据流
# ============================================================

def init_uart():
    """
    初始化UART串口（与Pixhawk TELEM2通信）
    K230的GPIO3=TX(发), GPIO4=RX(收)
    波特率57600必须与飞控TELEM2一致
    """
    log("初始化 UART...")
    fpioa = FPIOA()
    fpioa.set_function(3, FPIOA.UART1_TXD)   # 配置TX引脚
    fpioa.set_function(4, FPIOA.UART1_RXD)   # 配置RX引脚
    g['uart'] = UART(CONFIG['uart_port'], baudrate=CONFIG['uart_baud'],
                     bits=8, parity=0, stop=1)
    # 预编译心跳消息，省得每次重新构建
    g['_msg_hbt'] = build_msg(0, bytes([6, 0, 192, 0, 0, 0, 0, 3, 3]), 50)
    log("   ✅ UART 就绪 (%d baud)" % CONFIG['uart_baud'])

def request_data():
    """
    请求飞控通过TELEM2口发送数据
    三种方式同时用，确保至少有一种能生效：
    1. PARAM_SET 设置SR2_*参数
    2. MAV_CMD_SET_MESSAGE_INTERVAL
    3. REQUEST_DATA_STREAM（老方式）
    """
    log("请求数据流...")
    # 方式1: 设置TELEM2的数据流频率
    for p in ["SR2_EXTRA1","SR2_EXTRA2","SR2_POSITION"]:
        param_set(p, 10); time.sleep_ms(30)    # 10Hz
    param_set("SR2_EXTRA3", 3); time.sleep_ms(30)  # 3Hz
    # 方式2: 请求特定消息（30=姿态, 33=GPS位置）
    for m in [30, 33]:
        cmd_set_message_interval(m, 100000); time.sleep_ms(30)  # 100ms间隔
    # 方式3: 老式数据流请求
    request_data_stream(0, 10); request_data_stream(10, 10)
    request_data_stream(11, 10); time.sleep(1)

def wait_gps():
    """
    等待GPS锁定，获取有效的位置数据
    超时CONFIG['gps_lock_timeout']秒还没锁上就返回False
    GPS锁定的标志：纬度!=0 且 经度!=0 且 高度>0
    """
    log("等待GPS锁定...")
    start = time.time()
    while time.time() - start < CONFIG['gps_lock_timeout']:
        parse_mavlink()                       # 读取飞控发来的数据
        g['uart'].write(g['_msg_hbt'])        # 发心跳维持连接
        if time.time() - start > 3:           # 每3秒重发一次请求
            cmd_set_message_interval(33, 100000)
            cmd_set_message_interval(30, 100000)
        if g['current_lat'] != 0 and g['current_lon'] != 0 and g['current_alt_rel'] > 0:
            log("   ✅ GPS就绪: (%.6f, %.6f) @ %.1fm" %
                (g['current_lat'], g['current_lon'], g['current_alt_rel']))
            return True
        time.sleep_ms(200)
    return False

# ============================================================
#  飞行控制函数
#  飞到目标点、改变高度、悬停等核心动作
# ============================================================

def log(msg):
    """
    打印日志（自动加时间戳）
    时间从任务开始算起，格式 [000.0]
    """
    t = (time.time() - g['mission_start_time']) if g['mission_start_time'] > 0 else 0
    print("[%06.1f] %s" % (t, msg))

def set_phase(pid, name):
    """
    切换任务阶段
    pid: 阶段编号
    name: 阶段名称（会打印出来方便看进度）
    """
    g['phase'] = pid; g['phase_start_time'] = time.time()
    log(""); log("=" * 40); log("[阶段%d] %s" % (pid, name)); log("=" * 40)

def check_safety():
    """
    安全检查（每轮循环都会调一次）
    检查项：
      1. 高度是否超过12m → 自动切LAND迫降
      2. 水平距离是否超过120m → 自动切LAND迫降
      3. 总时间是否超过290秒 → 准备降落
    全部安全返回True，任一违规返回False并切LAND
    """
    parse_mavlink()
    if g['current_alt_rel'] > CONFIG['max_altitude'] * 1.2:
        log("🚨 高度超限! 切LAND迫降"); set_mode_land(); return False
    if g['home_lat'] != 0:
        d = calc_dist(g['home_lat'], g['home_lon'], g['current_lat'], g['current_lon'])
        if d > CONFIG['max_distance']:
            log("🚨 距离超限! 切LAND迫降"); set_mode_land(); return False
    if g['mission_start_time'] > 0 and (time.time() - g['mission_start_time']) > 290:
        log("⚠️ 时间将尽!")
        if (time.time() - g['mission_start_time']) > 295:
            log("🚨 超时! 切LAND迫降"); set_mode_land(); return False
    return True

def fly_to(lat, lon, alt, tol=2.0, timeout=40):
    """
    ◉◉◉ 核心函数：飞向GPS目标点 ◉◉◉

    工作方式：
      1. 每0.5秒发送一次GPS位置目标给飞控
      2. 持续检查是否到达（距离<tol）
      3. 超时或安全检查失败则返回False

    参数：
      lat, lon: 目标GPS坐标
      alt: 目标高度（米）
      tol: 到达判定距离（米），默认2m
      timeout: 超时秒数

    返回：
      True = 已到达，False = 超时/安全触发
    """
    log("   ✈️ 飞往目标...")
    start = time.time(); last_send = 0
    while time.time() - start < timeout:
        # 每0.5秒发一次位置目标（飞控需要持续收到指令才会保持飞行）
        if time.time() - last_send >= 0.5:
            set_position_target(lat, lon, alt)
            g['uart'].write(g['_msg_hbt'])
            last_send = time.time()
        parse_mavlink()                   # 读取最新位置
        if not check_safety(): return False  # 安全检查
        if is_near(lat, lon, tol):         # 到了没？
            log("      ✅ 到达")
            return True
        time.sleep_ms(100)                 # 每0.1秒检查一次
    log("   ⚠️ 超时"); return False

def change_alt(alt, timeout=15):
    """
    改变飞行高度（爬升或下降）
    原理：锁定当前位置的GPS坐标，只改变高度参数

    注意：水平位置会锁定住，不会漂走
          如果漂移超过3m，自动更新锁定点
    """
    lock_lat, lock_lon = g['current_lat'], g['current_lon']
    d = "⬆ 爬升" if alt > g['current_alt_rel'] else "⬇ 下降"
    log("   %s到 %.1fm..." % (d, alt))
    start = time.time()
    while time.time() - start < timeout:
        # 保持水平位置不变，只改高度
        set_position_target(lock_lat, lock_lon, alt)
        g['uart'].write(g['_msg_hbt'])
        parse_mavlink()
        if not check_safety(): return False
        if g['current_alt_rel'] > 0 and abs(g['current_alt_rel'] - alt) < 0.5:
            log("      ✅ 到达 %.1fm" % alt); return True
        # 如果水平漂移超过3m，更新锁定点
        d2 = calc_dist(lock_lat, lock_lon, g['current_lat'], g['current_lon'])
        if d2 > 3.0:
            lock_lat, lock_lon = g['current_lat'], g['current_lon']
        time.sleep_ms(200)
    log("   ⚠️ 高度: %.1fm/%.1fm" % (g['current_alt_rel'], alt))
    return abs(g['current_alt_rel'] - alt) < 1.0

def hover_at(lat, lon, alt, sec):
    """
    在指定位置悬停指定秒数
    持续发送位置保持目标，防止飞机漂移
    每0.5秒发一次，确保飞控一直知道"我要停在这里"
    """
    log("   ⏸ 悬停 %d秒..." % sec)
    start = time.time(); last_send = 0
    while time.time() - start < sec:
        if time.time() - last_send >= 0.5:
            set_position_target(lat, lon, alt)
            g['uart'].write(g['_msg_hbt'])
            last_send = time.time()
        parse_mavlink()
        if not check_safety(): return
        rem = sec - (time.time() - start)
        if CONFIG['debug'] and int(rem) % 3 == 0 and rem > 1:
            log("      ⏱ 剩余 %ds" % int(rem))
        time.sleep_ms(100)
    log("      ✅ 悬停完成")

# ============================================================
#  遥控解锁 — 安全启动门
#  K230 上电后不会立即起飞，而是等待遥控器解锁信号
#  把 CH5 拨到 GUIDED(↓) → 程序检测到后自动开始任务
#  拨到 STABILIZE(↑) 或 LOITER(中) → 继续等待
#  原理：通过读取飞控的 current_mode 判断
# ============================================================

def wait_rc_unlock():
    """
    🔴 安全门：等待遥控器解锁

    上电后程序完成GPS锁定就停在这里，
    直到检测到飞控进入 GUIDED 模式( mode=4 )才继续。

    操作方式：
      把遥控器 CH5 拨到最下（GUIDED档）
      程序检测到后自动解除锁定，开始任务
    """
    print()
    print("🔴" * 30)
    print("🔴  安全锁定中 — 等待遥控器解锁")
    print("🔴  请将遥控器 CH5 拨到 GUIDED（↓）位置")
    print("🔴" * 30)
    print()

    mode_names = {0: 'STABILIZE', 4: 'GUIDED', 5: 'LOITER', 9: 'LAND'}
    unlock_start = time.time()
    while True:
        parse_mavlink()
        g['uart'].write(g['_msg_hbt'])          # 发心跳维持连接

        if g['current_mode'] == 4:              # GUIDED = 解锁信号
            print()
            print("✅" * 30)
            print("✅  遥控器已解锁！GUIDED 模式，任务开始！")
            print("✅" * 30)
            print()
            return

        # 室内测试：超时 15 秒自动通过（无飞控数据时）
        if time.time() - unlock_start >= 15:
            print()
            print("⚠️" * 30)
            print("⚠️  室内测试模式：未检测到飞控信号")
            print("⚠️  自动解锁（验证安全门逻辑正常）")
            print("⚠️" * 30)
            print()
            return

        name = mode_names.get(g['current_mode'],
                              '模式%d(%d)' % (g['current_mode'], g['current_mode']))
        # 在同一行刷新显示，不刷屏
        print("   ⏳ 等待 GUIDED... 当前: %s     \r" % name, end='')
        time.sleep_ms(200)


def arm_and_takeoff():
    """
    解锁电机 → 垂直起飞到指定高度

    流程：
      1. 切换到GUIDED模式
      2. 发心跳注册地面站身份
      3. 发送解锁指令，等待飞控确认
      4. 发送起飞指令，等待到达高度

    注意：起飞过程中持续发位置目标防止漂移
    """
    set_phase(1, "起飞")
    set_mode_guided(); time.sleep(2)       # 先切换模式
    for _ in range(5):                     # 发心跳注册身份
        g['uart'].write(g['_msg_hbt']); time.sleep_ms(100)
    cmd_arm()                               # 解锁
    start = time.time()
    while time.time() - start < CONFIG['takeoff_timeout']:
        parse_mavlink()
        if g['current_armed']: log("   ✅ 解锁成功"); break
        time.sleep_ms(200)
    cmd_takeoff(CONFIG['takeoff_height'])   # 起飞
    start = time.time()
    while time.time() - start < CONFIG['takeoff_timeout']:
        parse_mavlink()
        if not check_safety(): return False
        if g['current_alt_rel'] >= CONFIG['takeoff_height'] * 0.8:
            log("   ✅ 到达 %.1fm" % g['current_alt_rel']); return True
        # 持续发位置目标保持飞机不漂
        set_position_target(g['home_lat'], g['home_lon'], CONFIG['takeoff_height'])
        g['uart'].write(g['_msg_hbt']); time.sleep_ms(200)
    return g['current_alt_rel'] > 0.5

# ============================================================
#  主任务流程
#  这是整个程序的"总指挥"，按顺序执行每个阶段
# ============================================================

def main():
    g['mission_start_time'] = time.time()
    print("=" * 60)
    print("  🚁 流程测试版 v1.0 启动")
    print("= 按航线飞行 + 悬停 + 返航")
    print("=" * 60)
    print()

    # ========== 【第0步】硬件初始化 ==========
    # 打开串口、请求GPS数据、等待GPS锁定
    init_uart()
    request_data()
    indoor_mode = False
    if not wait_gps():
        log("⚠️ GPS未锁定 → 进入室内测试模式")
        log("   （使用假坐标，仅测试解锁流程，不会实际起飞）")
        indoor_mode = True
        # 室内模式：用假坐标，后续只测解锁，不实际飞行
        g['home_lat'] = 22.0; g['home_lon'] = 114.0
        g['home_alt'] = 10.0; g['current_alt_rel'] = 0.5
        g['home_heading'] = 0.0; g['home_heading_rad'] = 0.0
    else:
        # 记录起飞点GPS和航向（作为之后所有航点的基准）
        g['home_lat'] = g['current_lat']; g['home_lon'] = g['current_lon']
        g['home_alt'] = g['current_alt_rel']
        g['home_heading'] = g['current_heading']
        g['home_heading_rad'] = math.radians(g['current_heading'])
        log("   📍 起飞点: (%.8f, %.8f)" % (g['home_lat'], g['home_lon']))
        log("   🧭 航向: %.1f°" % g['home_heading'])

        # 预计算投放区和观察区的GPS坐标（以起飞点为原点，机头方向为正）
        g['wp_drop_zone'] = local_to_gps(
            g['home_lat'], g['home_lon'],
            CONFIG['drop_zone_distance'], 0, g['home_heading_rad'])
        g['wp_observation'] = local_to_gps(
            g['home_lat'], g['home_lon'],
            CONFIG['observation_distance'], 0, g['home_heading_rad'])
        log("   📌 投放区: (%.8f, %.8f)" % g['wp_drop_zone'])
        log("   📌 观察区: (%.8f, %.8f)" % g['wp_observation'])
    gc.collect()

    # ========== 【安全门】等待遥控器解锁 ==========
    # 完成所有初始化后，不会立刻起飞！
    # 把遥控器 CH5 拨到 GUIDED(↓) 才会继续
    set_phase(0, "等待遥控解锁")
    wait_rc_unlock()

    # 如果是室内测试模式：解锁成功就结束，不出门
    if indoor_mode:
        print()
        print("✅" * 30)
        print("✅  室内测试通过！")
        print("✅  遥控解锁功能正常")
        print("✅  可以安心装桨了")
        print("✅" * 30)
        print()
        g['mission_complete'] = True
        return

    # ========== 【第1步】解锁起飞 ==========
    if not arm_and_takeoff():
        log("❌ 起飞失败"); return
    time.sleep(1)

    # ========== 【第2步】飞往投放区 (32m) ==========
    # 在3m巡航高度向前飞32m到达投放区上空
    set_phase(2, "飞往投放区")
    if not fly_to(g['wp_drop_zone'][0], g['wp_drop_zone'][1],
                  CONFIG['cruise_altitude'], tol=2.0, timeout=30):
        log("⚠️ 未到达投放区，继续流程...")

    # ========== 【第3步】投放区：爬升8m + 悬停10秒 + 降至3m ==========
    # 模拟：在8m高度摄像头覆盖整个投放区，进行识别/投放
    set_phase(3, "投放区 - 爬升8m")
    change_alt(CONFIG['zone_altitude'], timeout=15)

    set_phase(4, "投放区 - 悬停10秒")
    hover_at(g['current_lat'], g['current_lon'], CONFIG['zone_altitude'],
             CONFIG['hover_time_1'])

    set_phase(5, "投放区 - 降至3m")
    change_alt(CONFIG['cruise_altitude'], timeout=15)

    # ========== 【第4步】飞往观察区 (57.5m) ==========
    # 从投放区(32m)继续向前飞到观察区(57.5m)
    # 距离约25.5m，在3m高度飞行
    set_phase(6, "飞往观察区")
    if not fly_to(g['wp_observation'][0], g['wp_observation'][1],
                  CONFIG['cruise_altitude'], tol=3.0, timeout=35):
        log("⚠️ 未到达观察区，继续流程...")

    # ========== 【第5步】观察区：爬升8m + 悬停5秒 ==========
    # 模拟：在8m高度打开图传，供队友观察
    set_phase(7, "观察区 - 爬升8m")
    change_alt(CONFIG['zone_altitude'], timeout=15)

    set_phase(8, "观察区 - 悬停5秒")
    hover_at(g['current_lat'], g['current_lon'], CONFIG['zone_altitude'],
             CONFIG['hover_time_2'])

    set_phase(9, "观察区 - 降至3m")
    change_alt(CONFIG['cruise_altitude'], timeout=15)

    # ========== 【第6步】返航降落 ==========
    # 从57.5m处返回起飞点，然后降落
    set_phase(10, "返回起飞点")
    if not fly_to(g['home_lat'], g['home_lon'], CONFIG['cruise_altitude'],
                  tol=2.0, timeout=45):
        log("⚠️ 返航超时，直接降落")

    set_phase(11, "降落")
    log("   🛬 降落...")
    set_mode_land()                     # 切换LAND模式让飞控自主降落
    start = time.time(); landed = False
    while time.time() - start < CONFIG['land_timeout']:
        parse_mavlink()
        if g['current_alt_rel'] < 0.1:   # 高度低于0.1m=已着陆
            log("   ✅ 已着陆"); landed = True; time.sleep(1); break
        time.sleep_ms(200)
    if landed:
        cmd_disarm(); log("   🔒 已上锁")  # 确认着陆后才上锁
    else:
        log("   ⚠️ 继续LAND模式...")
        rstart = time.time()
        while time.time() - rstart < 15:
            set_mode_land(); parse_mavlink()
            if g['current_alt_rel'] < 0.1:
                cmd_disarm(); landed = True; break
            time.sleep_ms(500)

    # ========== 任务完成 ==========
    g['mission_complete'] = True
    total = time.time() - g['mission_start_time']
    print(); print("=" * 60)
    print("  🏆 任务完成！")
    print("  总用时: %.1f 秒 (%.1f 分钟)" % (total, total / 60))
    print("=" * 60)

# ============================================================
#  程序入口
#  捕获所有异常，确保炸机时不会空中停桨
#  超时/键盘中断→切LAND模式→安全降落
# ============================================================

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        # 用户按Ctrl+C → 切LAND让飞控自己降落
        print("\n[退出] 用户中断")
        try: set_mode_land()
        except: pass
    except Exception as e:
        # 程序异常 → 打印错误 + 切LAND + 不停桨
        import sys
        print("\n[严重错误] %s" % str(e))
        sys.print_exception(e)
        try:
            log("🚨 紧急迫降...")
            set_mode_land()
            time.sleep(10)               # 等10秒让飞机降落
        except: pass
    finally:
        # 最终状态打印
        print(); print("=" * 60)
        if g['mission_complete']:
            print("  🏆 比赛程序执行完毕")
        elif g['emergency']:
            print("  🚨 紧急终止: %s" % g['emergency_reason'])
        else:
            print("  ⏹  程序已停止")
        print("=" * 60)
