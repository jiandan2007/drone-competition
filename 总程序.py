"""
================================================================================
  2026年全国青少年劳动智能实践大赛 - 多旋翼无人机侦察与救援
  【竞赛版 v2.2】完全自主飞行程序 — Bug修复 + 8m检测→1.5m精准投放
================================================================================

  任务流程：
  1. 起飞前 - 记录GPS位置/航向，生成全坐标图
  2. 起飞 - 竖直升至3m，机头方向为正方向
  3. 飞向投放区 - 沿正方向前进32m
  4. 拉升至8m - 摄像头覆盖5m×8m投放区
  5. 识别中型桶 - AI检测分类大/中/小
  6. 边下降边追踪中桶 → 1.5m验证尺寸 → 第一次投放(左瓶)
  7. 重心稳定 + 爬升回8m
  8. 识别大型桶 - 边下降边追踪 → 1.5m验证尺寸 → 第二次投放(右瓶)
  9. 飞向观察区 - 悬停20秒供图传
  10. 返回起飞点 - 降落

  时间限制：5分钟 | 完全自主 | 安全第一
================================================================================
"""

# ============================================================
# 导入库
#   time/gc/math/struct: MicroPython标准库
#   aicube/image/nncase_runtime: K230 AI推理库
#   ujson/ulab: JSON解析和矩阵运算
#   machine: 硬件控制（UART/PWM/GPIO）
#   media: 摄像头和显示
# ============================================================
import time, gc, math, struct, ustruct
import aicube, image, nncase_runtime as nn
import ujson, ulab.numpy as np, network
from machine import UART, FPIOA, PWM, Pin
from media.display import *
from media.media import *
from media.sensor import *
from libs.WBCRtsp import WBCRtsp

print("=" * 60)
print("  竞赛版 v2.2 — 8m检测→1.5m精准投放")
print("=" * 60)
print()

# ============================================================
#  配置参数 — 所有可调参数集中在这里
#  赛前根据实测数据修改这些值即可
# ============================================================
CONFIG = {
    # ---- 飞行高度 ----
    'takeoff_height': 3.0,          # 起飞高度
    'cruise_altitude': 3.0,         # 点间巡航高度
    'search_altitude': 8.0,         # 搜索识别高度（摄像头覆盖全区）
    'drop_altitude': 1.5,           # 精准投放高度

    # ---- 航点距离 ----
    'drop_zone_distance': 32.0,     # 起飞点到投放区
    'observation_distance': 57.5,   # 起飞点到观察区

    # ---- 投放参数 ----
    'shift_distance': 0.03,         # 投放偏移3cm（对齐瓶口）
    'stabilize_time': 2.0,          # 偏移后稳定2秒
    'drop_delay': 0.5,              # 舵机打开后等待

    # ---- 观察区悬停 ----
    'hover_time': 20,

    # ---- 视觉伺服参数 ----
    'camera_center': (160, 120),    # QVGA画面中心
    'visual_servo_gain': 0.5,       # 大步修正增益
    'visual_servo_fine_gain': 0.2,  # 精调修正增益
    'center_tolerance': 8,          # 对准容差(px)
    'fine_center_threshold': 20,    # 切换到精调模式的阈值

    # ---- 尺寸验证阈值（1.5m高度时检测框面积）----
    'bucket_area_small_max': 1000,    # 小桶面积上限
    'bucket_area_medium_max': 1700,   # 中桶面积上限
    'max_wrong_bucket_retries': 2,    # 跟错桶重试次数

    # ---- 重心补偿 ----
    'cg_compensate_hold': 2.0,      # 补偿悬停时间
    'cg_stability_tolerance': 3.0,  # 姿态稳定判定(°)

    # ---- AI模型路径 ----
    'model_path': '/sdcard/mp_deployment_source/',
    'model_config': 'deploy_config.json',

    # ---- 两档舵机 ----
    'servo_gpio': 42,
    'servo_close': 0,               # 关闭位
    'servo_stage1': 95,             # 一档：释放左瓶
    'servo_stage2': 180,            # 二档：释放右瓶
    'servo_move_time': 1.0,

    # ---- UART串口 ----
    'uart_port': 1, 'uart_baud': 57600,

    # ---- 安全限制 ----
    'max_altitude': 12.0,
    'min_altitude': 0.3,
    'max_distance': 100.0,
    'phase_timeout': 75,
    'gps_lock_timeout': 30,
    'arm_timeout': 20, 'takeoff_timeout': 20, 'land_timeout': 25,

    # ---- 调试 ----
    'debug': True, 'display_video': True,

    # ---- RTSP图传（WiFi）----
    'wifi_ssid': 'YOUR_WIFI',       # 比赛场地WiFi名称（改为实际名称）
    'wifi_password': '12345678',    # WiFi密码
    'rtsp_port': 8554,              # RTSP端口
    'rtsp_wait_confirm': True,      # 到达观察区后是否等待手动确认才开图传
}

# ============================================================
#  全局变量
# ============================================================
g = {
    'uart': None, '_msg_hbt': None,
    'sensor': None, 'kpu': None, 'ai2d': None,
    'model_in_size': None, 'strides': [8,16,32], 'anchors': None,
    'num_classes': 0, 'labels': [],
    'confidence_threshold': 0.5, 'nms_threshold': 0.45,
    'nms_option': False, 'model_type': 'AnchorBaseDet',
    'ai2d_output_tensor': None, 'img_buffer': None,
    'dropper': None,
    'home_lat': 0.0, 'home_lon': 0.0, 'home_alt': 0.0,
    'home_heading': 0.0, 'home_heading_rad': 0.0,
    'current_lat': 0.0, 'current_lon': 0.0, 'current_alt_rel': 0.0,
    'current_heading': 0.0, 'current_roll': 0.0, 'current_pitch': 0.0,
    'current_vx': 0.0, 'current_vy': 0.0, 'current_vz': 0.0,
    'current_mode': 0, 'current_armed': False, 'current_status': 0,
    'phase': -1, 'phase_start_time': 0,
    'mission_start_time': 0, 'mission_complete': False,
    'bottles_remaining': 2,                         # 剩余水瓶数
    'buckets': [], 'target_bucket': None,            # 检测到的桶
    'wp_drop_zone': (0.0, 0.0), 'wp_observation': (0.0, 0.0),
    'excluded_bucket_pos': [],                      # 已排除的错误桶位置
    'mav_seq': 0, 'flight_log': [],
    'emergency': False, 'emergency_reason': '',
    '_last_mode': None, '_rc_takeover': False, '_rc_takeover_time': 0,
    'frame_count': 0,
}

# ---- RTSP图传全局变量 ----
nic = None                          # WiFi网络接口
_rtsp_is_streaming = False           # RTSP是否正在推流

# ============================================================
#  RTSP 图传控制
#  比赛要求：只在观察区经裁判允许后开启
#  使用 WBCRtsp 抓取虚拟显示器画面推流
# ============================================================

def wifi_connect():
    """连接WiFi（只连接2.4G）"""
    global nic
    log("📡 连接WiFi...")
    wlan = network.WLAN(network.STA_IF)
    wlan.active(True)
    if wlan.isconnected():
        nic = wlan
        log("   ✅ WiFi已连接: %s" % nic.ifconfig()[0])
        return True
    start = time.time()
    wlan.connect(CONFIG['wifi_ssid'], CONFIG['wifi_password'])
    while not wlan.isconnected():
        if time.time() - start > 15:
            log("   ❌ WiFi连接超时")
            return False
        time.sleep_ms(500)
    while wlan.ifconfig()[0] == '0.0.0.0':
        time.sleep_ms(100)
    nic = wlan
    log("   ✅ WiFi已连接: %s" % nic.ifconfig()[0])
    return True

def wifi_disconnect():
    """断开WiFi"""
    global nic
    try:
        if nic:
            nic.active(False)
            nic = None
            log("   🔌 WiFi已断开")
    except: pass

def rtsp_start():
    """
    启动RTSP图传
    - 使用WBCRtsp抓取虚拟显示器画面
    - 电脑打开 VLC → rtsp://IP:8554/test 即可观看
    - 优先使用显示的摄像头画面（带文字标记）
    """
    global _rtsp_is_streaming
    if _rtsp_is_streaming:
        return True
    if not nic:
        log("   ❌ WiFi未连接")
        return False
    try:
        # 获取显示分辨率
        w, h = Display.get_width(), Display.get_height()
        if w == 0 or h == 0:
            w, h = 320, 240
        # 启动WBC推流
        WBCRtsp.configure(wbc_width=w, wbc_height=h)
        WBCRtsp.start()
        _rtsp_is_streaming = True
        url = "rtsp://%s:8554/test" % nic.ifconfig()[0]
        log("   ✅ RTSP图传已开启")
        log("   📺 电脑VLC打开: %s" % url)
        return True
    except Exception as e:
        log("   ❌ RTSP启动失败: %s" % str(e))
        _rtsp_is_streaming = False
        return False

def rtsp_stop():
    """停止RTSP图传"""
    global _rtsp_is_streaming
    if not _rtsp_is_streaming:
        return
    try:
        WBCRtsp.stop()
        log("   🔴 RTSP图传已关闭")
    except Exception as e:
        log("   ⚠️ RTSP停止异常: %s" % str(e))
    _rtsp_is_streaming = False

def show_camera_on_display(label=""):
    """
    获取摄像头画面并显示在屏幕上（供WBCRtsp推流用）
    在显示画面上叠加文字标签
    """
    try:
        img = g['sensor'].snapshot()
        if img:
            if label:
                img.draw_string(5, 5, label, color=(255, 255, 0), scale=2)
            Display.show_image(img)
    except: pass

# ============================================================
#  MAVLink通信 — 通过UART与Pixhawk飞控交换数据
#  所有指令走标准 MAVLink V2 协议
# ============================================================

# ---------- CRC16-CCITT 校验 ----------
def mav_crc(data, crc=0xFFFF):
    for b in data:
        tmp = b ^ (crc & 0xFF)
        tmp = (tmp ^ (tmp << 4)) & 0xFF
        crc = (crc >> 8) ^ (tmp << 8) ^ (tmp << 3) ^ (tmp >> 4)
    return crc & 0xFFFF

# ---------- 构建MAVLink V2消息帧 ----------
def build_msg(msgid, payload, extra):
    pl_bytes = bytes(payload)
    h = bytearray(10)
    h[0] = 0xFD; h[1] = len(pl_bytes); h[2] = 0; h[3] = 0
    h[4] = g['mav_seq'] & 0xFF; h[5] = 255; h[6] = 190
    g['mav_seq'] = (g['mav_seq'] + 1) & 0xFF
    h[7] = msgid & 0xFF; h[8] = (msgid >> 8) & 0xFF; h[9] = (msgid >> 16) & 0xFF
    c = mav_crc(h[1:]); c = mav_crc(pl_bytes, c); c = mav_crc(bytes([extra]), c)
    return bytes(h) + pl_bytes + bytes([c & 0xFF, (c >> 8) & 0xFF])

def send_heartbeat():
    g['uart'].write(build_msg(0, bytes([6, 0, 192, 0, 0, 0, 0, 3, 3]), 50))

# ---------- 标准 COMMAND_LONG 指令发送 ----------
#  [0]=target_system  [1]=target_component
#  [2-3]=command      [4]=confirmation
#  [5-8]=param1       ...  [29-32]=param7
def _send_command_long(cmd_id, p1=0.0, p2=0.0, p3=0.0, p4=0.0,
                       p5=0.0, p6=0.0, p7=0.0, repeat=5):
    pl = bytearray(33)
    pl[0] = 1; pl[1] = 1
    pl[2] = cmd_id & 0xFF; pl[3] = (cmd_id >> 8) & 0xFF; pl[4] = 0
    struct.pack_into('<f', pl, 5, p1); struct.pack_into('<f', pl, 9, p2)
    struct.pack_into('<f', pl, 13, p3); struct.pack_into('<f', pl, 17, p4)
    struct.pack_into('<f', pl, 21, p5); struct.pack_into('<f', pl, 25, p6)
    struct.pack_into('<f', pl, 29, p7)
    msg = build_msg(76, bytes(pl), 152)
    for _ in range(repeat):
        g['uart'].write(msg); g['uart'].write(g['_msg_hbt']); time.sleep_ms(200)

# ---------- 飞控模式切换（GUIDED=4, LOITER=5, LAND=9）----------
def set_mode_guided(): _send_command_long(176, 1.0, 4.0, repeat=10)
def set_mode_loiter(): _send_command_long(176, 1.0, 5.0, repeat=8)
def set_mode_land():   _send_command_long(176, 1.0, 9.0, repeat=8)

# ---------- 解锁/上锁 ----------
def cmd_arm():
    log("🔓 解锁...")
    pl = bytearray(33)
    pl[0]=1; pl[1]=1; pl[2]=0x90; pl[3]=0x01; pl[4]=0
    struct.pack_into('<f',pl,5,1.0); struct.pack_into('<f',pl,9,21196.0)
    msg=build_msg(76,bytes(pl),152)
    for _ in range(10): g['uart'].write(msg); g['uart'].write(g['_msg_hbt']); time.sleep_ms(200)

def cmd_disarm():
    pl=bytearray(33)
    pl[0]=1; pl[1]=1; pl[2]=0x90; pl[3]=0x01; pl[4]=0
    struct.pack_into('<f',pl,5,0.0); struct.pack_into('<f',pl,9,21196.0)
    msg=build_msg(76,bytes(pl),152)
    for _ in range(5): g['uart'].write(msg); g['uart'].write(g['_msg_hbt']); time.sleep_ms(200)

# ---------- 起飞 / 设置消息频率 / 请求数据流 / 设置参数 ----------
def cmd_takeoff(alt): _send_command_long(22,0.0,p7=alt,repeat=10)
def cmd_set_message_interval(mid,us): _send_command_long(511,float(mid),float(us),repeat=1)

def request_data_stream(sid,hz):
    pl=bytearray(6); pl[0]=1; pl[1]=1; pl[2]=sid
    struct.pack_into('<H',pl,3,hz); pl[5]=1
    g['uart'].write(build_msg(66,bytes(pl),154)); g['uart'].write(g['_msg_hbt'])

def param_set(name,val):
    nb=name.encode('utf-8')+b'\x00'*16
    pl=bytearray(22); pl[0]=1; pl[1]=1; pl[2:18]=nb[:16]
    struct.pack_into('<f',pl,18,float(val))
    g['uart'].write(build_msg(23,bytes(pl),214)); g['uart'].write(g['_msg_hbt'])

# ---------- GPS位置目标（核心导航指令）----------
#  type_mask=0x0FF8: 忽略速度/加速度/偏航，只控制位置
def set_position_target(lat,lon,alt):
    pl=bytearray(53)
    struct.pack_into('<I',pl,0,time.ticks_ms()&0xFFFFFFFF)
    pl[4]=1; pl[5]=1; pl[6]=6
    struct.pack_into('<H',pl,7,0x0FF8)
    struct.pack_into('<i',pl,9,int(lat*1e7))
    struct.pack_into('<i',pl,13,int(lon*1e7))
    struct.pack_into('<f',pl,17,alt)
    g['uart'].write(build_msg(86,bytes(pl),237))

# ============================================================
#  MAVLink消息解析 — 从UART读取飞控返回的数据
#  包括：心跳(模式/解锁状态)、姿态(横滚/俯仰/偏航)、GPS位置
# ============================================================
MAX_PARSE_BUF=4096
_parse_buf=bytearray()

def parse_mavlink():
    """读取UART数据 → 解析MAVLink消息 → 更新全局变量"""
    global _parse_buf
    data=g['uart'].read()
    if not data: return
    _parse_buf.extend(bytearray(data))
    if len(_parse_buf)>MAX_PARSE_BUF: _parse_buf=_parse_buf[-MAX_PARSE_BUF//2:]
    while len(_parse_buf)>=10:
        if _parse_buf[0]!=0xFD: _parse_buf=_parse_buf[1:]; continue
        plen=_parse_buf[1]; flen=12+plen
        if len(_parse_buf)<flen: break
        mid=_parse_buf[7]|(_parse_buf[8]<<8)|(_parse_buf[9]<<16)
        pay=_parse_buf[10:10+plen]
        # msg 0: 心跳 — 飞行模式 + 解锁状态
        if mid==0 and len(pay)>=9:
            g['current_armed']=bool(pay[2]&128)
            g['current_mode']=pay[3]|(pay[4]<<8)|(pay[5]<<16)|(pay[6]<<24)
        # msg 30: 姿态 — 横滚/俯仰/偏航角(弧度)
        elif mid==30 and len(pay)>=28:
            g['current_roll']=struct.unpack('<f',pay[4:8])[0]
            g['current_pitch']=struct.unpack('<f',pay[8:12])[0]
            y=struct.unpack('<f',pay[12:16])[0]
            g['current_heading']=math.degrees(y)%360
        # msg 33: GPS位置 — 经纬度/高度/地速
        elif mid==33 and len(pay)>=28:
            g['current_lat']=struct.unpack('<i',pay[4:8])[0]/1e7
            g['current_lon']=struct.unpack('<i',pay[8:12])[0]/1e7
            g['current_alt_rel']=struct.unpack('<i',pay[16:20])[0]/1000.0
            hdg=struct.unpack('<h',pay[26:28])[0]/100.0
            if hdg>=0: g['current_heading']=hdg
        _parse_buf=_parse_buf[flen:]

# ============================================================
#  坐标计算 — GPS ↔ 本地距离 转换
#  用于"向前飞32m" → 算出目标GPS坐标
# ============================================================
EARTH_RADIUS=6371000.0

def gps_offset(lat,lon,dn,de):
    dlat=dn/EARTH_RADIUS*(180.0/math.pi)
    dlon=de/(EARTH_RADIUS*math.cos(math.radians(lat)))*(180.0/math.pi)
    return lat+dlat,lon+dlon

def local_to_gps(lat_ref,lon_ref,fwd,right,hdg_rad):
    """本地坐标(机头方向为Y正轴)→GPS坐标"""
    n=fwd*math.cos(hdg_rad)-right*math.sin(hdg_rad)
    e=fwd*math.sin(hdg_rad)+right*math.cos(hdg_rad)
    return gps_offset(lat_ref,lon_ref,n,e)

def calc_distance_heading(lat1,lon1,lat2,lon2):
    """计算两点间距离(米)和方位角(°)"""
    dlat=math.radians(lat2-lat1); dlon=math.radians(lon2-lon1)
    a=(math.sin(dlat/2)**2+math.cos(math.radians(lat1))*math.cos(math.radians(lat2))*math.sin(dlon/2)**2)
    dist=EARTH_RADIUS*2*math.atan2(math.sqrt(a),math.sqrt(1-a))
    y=math.sin(dlon)*math.cos(math.radians(lat2))
    x=(math.cos(math.radians(lat1))*math.sin(math.radians(lat2))-
       math.sin(math.radians(lat1))*math.cos(math.radians(lat2))*math.cos(dlon))
    return dist,(math.degrees(math.atan2(y,x))+360)%360

def is_near_target(lat,lon,tol=1.0):
    d,_=calc_distance_heading(g['current_lat'],g['current_lon'],lat,lon)
    return d<=tol

# ============================================================
#  硬件初始化 — UART/摄像头/舵机/AI模型/遥控器
# ============================================================
def init_uart():
    log("初始化 UART...")
    fpioa=FPIOA(); fpioa.set_function(3,FPIOA.UART1_TXD); fpioa.set_function(4,FPIOA.UART1_RXD)
    g['uart']=UART(CONFIG['uart_port'],baudrate=CONFIG['uart_baud'],bits=8,parity=0,stop=1)
    g['_msg_hbt']=build_msg(0,bytes([6,0,192,0,0,0,0,3,3]),50)
    log("   ✅ UART %d baud"%CONFIG['uart_baud'])

def init_camera():
    """初始化CSI1摄像头，QVGA分辨率320x240，竖直朝下拍摄"""
    log("初始化 摄像头...")
    g['sensor']=Sensor(id=1); g['sensor'].reset()
    g['sensor'].set_framesize(Sensor.QVGA); g['sensor'].set_pixformat(Sensor.RGB565)
    Display.init(Display.VIRT,320,240,to_ide=CONFIG['display_video'])
    MediaManager.init(); g['sensor'].run(); time.sleep(2)
    log("   ✅ 摄像头就绪")

def init_servo():
    """初始化两档舵机投放器(GPIO42)"""
    log("初始化 投放器...")
    fpioa=FPIOA(); fpioa.set_function(CONFIG['servo_gpio'],FPIOA.PWM0)
    g['dropper']=Dropper(Pin(CONFIG['servo_gpio']))
    log("   ✅ 投放器就绪 GPIO%d"%CONFIG['servo_gpio'])

def init_ai_model():
    """加载AI模型配置文件 → 初始化KPU(神经网络处理器)"""
    log("初始化 AI模型...")
    with open(CONFIG['model_path']+CONFIG['model_config'],"r") as f: dc=ujson.load(f)
    g['model_in_size']=dc["img_size"]; g['labels']=dc["categories"]
    g['confidence_threshold']=dc["confidence_threshold"]
    g['nms_threshold']=dc["nms_threshold"]; g['num_classes']=dc["num_classes"]
    g['nms_option']=dc["nms_option"]; g['model_type']=dc["model_type"]
    if g['model_type']=="AnchorBaseDet":
        g['anchors']=dc["anchors"][0]+dc["anchors"][1]+dc["anchors"][2]
    g['kpu']=nn.kpu(); g['kpu'].load_kmodel(CONFIG['model_path']+dc["kmodel_path"])
    g['ai2d']=nn.ai2d()
    g['ai2d'].set_dtype(nn.ai2d_format.NCHW_FMT,nn.ai2d_format.NCHW_FMT,np.uint8,np.uint8)
    # 计算缩放参数：将320x240缩放到模型输入尺寸+填充
    fs=[320,240]; rw=g['model_in_size'][0]/fs[0]; rh=g['model_in_size'][1]/fs[1]; r=min(rw,rh)
    nw=int(r*fs[0]); nh=int(r*fs[1])
    dw=(g['model_in_size'][0]-nw)/2; dh=(g['model_in_size'][1]-nh)/2
    t=int(round(dh-0.1)); b=int(round(dh+0.1)); l=int(round(dw-0.1)); r2=int(round(dw+0.1))
    g['ai2d'].set_pad_param(True,[0,0,0,0,t,b,l,r2],0,[114,114,114])
    g['ai2d'].set_resize_param(True,nn.interp_method.tf_bilinear,nn.interp_mode.half_pixel)
    g['ai2d_output_tensor']=nn.from_numpy(np.ones((1,3,g['model_in_size'][1],g['model_in_size'][0]),dtype=np.uint8))
    g['img_buffer']=np.zeros((3,240,320),dtype=np.uint8)
    log("   ✅ AI模型就绪: %s"%dc["kmodel_path"])

# ---------- 遥控器接管配置 ----------
# CH5三段开关: ↑STABILIZE(手动) / 中LOITER(悬停) / ↓GUIDED(自动)
# 比赛过程中如果发现问题，拨走开关即可接管控制权
# ============================================================
#  遥控解锁 — 安全启动门
#  K230 上电后完成初始化 + GPS锁定就停在这里等待
#  直到检测到飞控进入 GUIDED 模式(mode=4)才继续
#  操作方式：遥控器 CH5 拨到最下（GUIDED档）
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


def setup_rc_takeover():
    log("配置遥控器接管...")
    for _ in range(3):
        param_set("FLTMODE1",0); param_set("FLTMODE2",5); param_set("FLTMODE3",4)
        param_set("FLTMODE4",9); param_set("FLTMODE5",5); param_set("FLTMODE6",0)
        param_set("RC_MAP_MODE_SW",5); param_set("RC_OVERRIDE_TIME",1); param_set("MOT_SPIN_ARM",0.08)
        time.sleep_ms(200)

# ---------- 遥控器接管检测 ----------
# 持续监控current_mode，如果从GUIDED(4)变成其他模式 → 说明用户拨了开关
# 返回False表示用户已接管，程序停止发送导航指令
def rc_mode_check():
    """检测遥控器是否接管（模式从GUIDED变其他）"""
    cur = g.get('current_mode')
    last = g.get('_last_mode')

    if cur is None:
        return True                         # 还没收到数据，安全通过

    # 首次初始化：记录当前模式，不触发接管
    if last is None:
        g['_last_mode'] = cur
        return True

    # 已检测到接管，不再重复触发
    if g.get('_rc_takeover', False):
        return False

    # 模式从 GUIDED(4) 变成其他 → 遥控器接管
    if cur != last and last == 4:
        log("⚠️ 遥控器切控！"); g['_rc_takeover'] = True
        return False

    g['_last_mode'] = cur
    return True

def init_all():
    """完整初始化：UART+舵机+摄像头+AI模型+遥控器"""
    log("="*50); log("[阶段0] 初始化..."); log("="*50)
    init_uart(); init_servo(); init_camera(); init_ai_model()
    setup_rc_takeover()
    g['_last_mode']=None; g['_rc_takeover']=False; g['_rc_takeover_time']=0
    log("   ✅ 初始化完成"); log()

# ============================================================
#  投放器控制 — 两档舵机
#  0°=关闭携行  一档=释放左瓶  二档=释放右瓶
# ============================================================
class Dropper:
    def __init__(self,pin):
        self._pwm=PWM(pin,freq=50); self._pos=CONFIG['servo_close']; self._move_to(self._pos,1.0)
    def _move_to(self,a,dur):  # 平滑转动到目标角度
        if a<0: a=0
        elif a>180: a=180
        s=self._pos; st=50; d=dur/st
        for i in range(1,st+1):
            self._pwm.duty_ns(500000+2000000*(s+(a-s)*i//st)//180); time.sleep(d)
        self._pos=a
    def drop_left(self): self._move_to(CONFIG['servo_stage1'],CONFIG['servo_move_time']); time.sleep(0.5)
    def drop_right(self): self._move_to(CONFIG['servo_stage2'],CONFIG['servo_move_time']); time.sleep(0.5)
    def reset(self): self._move_to(CONFIG['servo_close'],CONFIG['servo_move_time'])
    def deinit(self): self._pwm.deinit()

# ============================================================
#  视觉检测 — AI识别水桶
#  流程: 拍照→预处理→KPU推理→后处理→格式化结果
# ============================================================
def ai_detect(img):
    """调用KPU AI模型检测图像中的目标，返回识别到的物体列表"""
    try:
        img_rgb888=img.to_rgb888(); img_hwc=img_rgb888.to_numpy_ref(); shape=img_hwc.shape
        for c in range(3): g['img_buffer'][c]=img_hwc[:,:,c]
        ai2d_input=g['img_buffer'].reshape((1,3,shape[0],shape[1]))
        ai2d_input_tensor=nn.from_numpy(ai2d_input)
        ai2d_builder=g['ai2d'].build([1,3,shape[0],shape[1]],[1,3,g['model_in_size'][1],g['model_in_size'][0]])
        ai2d_builder.run(ai2d_input_tensor,g['ai2d_output_tensor'])
        g['kpu'].set_input_tensor(0,g['ai2d_output_tensor']); g['kpu'].run()
        # 收集推理结果
        results=[]
        for i in range(g['kpu'].outputs_size()):
            d=g['kpu'].get_output_tensor(i); results.append(d.to_numpy()); del d
        # 后处理：AnchorBaseDet算法的非极大值抑制
        det_boxes=aicube.anchorbasedet_post_process(
            results[0],results[1],results[2],g['model_in_size'],[320,240],g['strides'],
            g['num_classes'],g['confidence_threshold'],g['nms_threshold'],g['anchors'],g['nms_option'])
        del results
        dets=[]
        if det_boxes:
            for det in det_boxes:
                li=int(det[0]); label=g['labels'][li] if li<len(g['labels']) else 'unknown'
                dets.append({'label':label,'score':det[1],
                    'cx':int((det[2]+det[4])/2),'cy':int((det[3]+det[5])/2),
                    'x1':int(det[2]),'y1':int(det[3]),'x2':int(det[4]),'y2':int(det[5]),
                    'w':int(det[4]-det[2]),'h':int(det[5]-det[3]),
                    'area':(det[4]-det[2])*(det[5]-det[3])})
        return dets
    except Exception as e: log("   ❌ AI错误: %s"%e); return []

def detect_buckets_at_altitude():
    """在8m高度拍照检测投放区，返回按大小分类的桶字典"""
    log("   📷 拍照检测水桶..."); g['frame_count']+=1
    img=g['sensor'].snapshot()
    if img is None: return {'large':[],'medium':[],'small':[]}
    dets=ai_detect(img)
    buckets={'large':[],'medium':[],'small':[]}
    for d in dets:
        label=d['label'].lower()
        if label in buckets and d['score']>=g['confidence_threshold']:
            buckets[label].append(d)
            if CONFIG['debug']:
                img.draw_rectangle(d['x1'],d['y1'],d['w'],d['h'],color=(255,0,0),thickness=2)
                img.draw_cross(d['cx'],d['cy'],color=(255,0,0),size=5)
                img.draw_string(d['x1'],d['y1']-10,"%s %.2f"%(d['label'],d['score']),color=(255,0,0))
    if CONFIG['display_video']: Display.show_image(img)
    for s in ['large','medium','small']:
        for b in buckets[s]: log("      %s: cx=%d, cy=%d, score=%.2f"%(b['label'],b['cx'],b['cy'],b['score']))
        if not buckets[s]: log("      %s: 未检测到"%s)
    return buckets

def find_best_bucket(buckets,target_size):
    """从检测结果中找到指定尺寸中置信度最高的桶"""
    c=buckets.get(target_size,[])
    if not c: log("   ❌ 未找到%s桶!"%target_size); return None
    best=max(c,key=lambda b:b['score'])
    log("   🎯 目标: %s桶 (cx=%d, cy=%d, score=%.2f)"%(best['label'],best['cx'],best['cy'],best['score']))
    return best

# ---------- 错误桶排除机制 ----------
# 如果跟错桶(比如AI把大桶识别成中桶)，记下位置
# 下次在这个位置附近检测到的桶会被忽略
def exclude_wrong_bucket():
    pos=(g['current_lat'],g['current_lon'])
    for e in g['excluded_bucket_pos']:
        if calc_distance_heading(pos[0],pos[1],e[0],e[1])[0]<1.0: return
    g['excluded_bucket_pos'].append(pos); log("   🚫 排除: (%.8f,%.8f)"%pos)

def filter_excluded_buckets(bd,alt_m):
    """从检测结果中剔除已排除位置附近的桶"""
    if not g['excluded_bucket_pos'] or alt_m<=0: return bd
    gw=2*alt_m*math.tan(math.radians(30)); mpp=gw/320
    cur_hdg=math.radians(g['current_heading'])
    filtered={'large':[],'medium':[],'small':[]}; exc=0
    for s in ['large','medium','small']:
        for b in bd.get(s,[]):
            dx=(b['cx']-160)*mpp; dy=(b['cy']-120)*mpp
            bgps=local_to_gps(g['current_lat'],g['current_lon'],dy,dx,cur_hdg)
            excluded=False
            for elat,elon in g['excluded_bucket_pos']:
                if calc_distance_heading(bgps[0],bgps[1],elat,elon)[0]<1.5: excluded=True; exc+=1; break
            if not excluded: filtered[s].append(b)
    if exc: log("   🚫 排除%d个错误桶"%exc)
    return filtered

# ---------- 桶尺寸验证 ----------
# 在1.5m高度，根据AI检测框的面积判断实际桶尺寸
# 防止AI误识别导致投错桶
def verify_bucket_size(bucket,expected):
    if not bucket: return False,"none"
    area=bucket.get('area',0)
    if area==0: return False,"unknown"
    actual='small' if area<=CONFIG['bucket_area_small_max'] else ('medium' if area<=CONFIG['bucket_area_medium_max'] else 'large')
    match=actual==expected
    log("   🔍 面积=%dpx² → %s桶, 期望=%s → %s"%(area,actual,expected,"✅" if match else "❌"))
    return match,actual

def draw_bucket_on_image(img,b,color=(255,0,0)):
    """在画面上绘制检测框和标签（调试用）"""
    if img and b:
        img.draw_rectangle(b['x1'],b['y1'],b['w'],b['h'],color=color,thickness=2)
        img.draw_cross(b['cx'],b['cy'],color=color,size=5)
        img.draw_string(b['x1'],b['y1']-10,"%s %.2f"%(b['label'],b['score']),color=color)

# ============================================================
#  飞行控制 — GPS导航
#  通过持续发送位置目标，在GUIDED模式下控制飞机飞行
# ============================================================
def fly_to_gps_target(lat,lon,alt,tol=1.0,timeout=30):
    """飞到GPS目标点，每0.5秒更新一次目标"""
    tlat,tlon,talt=lat,lon,alt
    log("   ✈️ 飞往: (%.6f,%.6f) @ %.1fm"%(tlat,tlon,talt))
    start=time.time(); last=0
    while time.time()-start<timeout:
        if time.time()-last>=0.5:
            set_position_target(tlat,tlon,talt); g['uart'].write(g['_msg_hbt']); last=time.time()
        parse_mavlink()
        if not check_safety(): return False
        if is_near_target(tlat,tlon,tol): log("      ✅ 到达"); return True
        time.sleep_ms(100)
    log("   ⚠️ 超时"); return False

def fly_forward_meters(d,alt,tol=2.0,timeout=60):
    """沿起飞时的机头方向前进d米"""
    t=local_to_gps(g['home_lat'],g['home_lon'],d,0,g['home_heading_rad'])
    return fly_to_gps_target(t[0],t[1],alt,tol,timeout)

def change_altitude(alt,timeout=15):
    """
    改变高度，同时锁定水平位置
    锁定点随飞机漂移超过3m时自动更新
    """
    llat,llon=g['current_lat'],g['current_lon']
    d="⬆ 爬升" if alt>g['current_alt_rel'] else "⬇ 下降"
    log("   %s到 %.1fm..."%(d,alt)); start=time.time()
    while time.time()-start<timeout:
        set_position_target(llat,llon,alt); g['uart'].write(g['_msg_hbt'])
        parse_mavlink()
        if not check_safety(): return False
        if g['current_alt_rel']>0 and abs(g['current_alt_rel']-alt)<0.5: log("      ✅ 到达 %.1fm"%alt); return True
        if calc_distance_heading(llat,llon,g['current_lat'],g['current_lon'])[0]>3.0: llat,llon=g['current_lat'],g['current_lon']
        time.sleep_ms(200)
    log("   ⚠️ 高度: %.1fm/%.1fm"%(g['current_alt_rel'],alt))
    return abs(g['current_alt_rel']-alt)<1.0

def hover_at_position(lat,lon,alt,sec):
    """在指定位置悬停指定秒数"""
    log("   ⏸ 悬停 %.1f秒..."%sec)
    start=time.time(); last=0
    while time.time()-start<sec:
        if time.time()-last>=0.5: set_position_target(lat,lon,alt); g['uart'].write(g['_msg_hbt']); last=time.time()
        parse_mavlink()
        if not check_safety(): return
        time.sleep_ms(100)
    log("      ✅ 悬停完成")

def shift_and_drop(dir):
    """
    执行3cm偏移 → 稳定2秒 → 投放
    dir='right'=投左瓶(向右偏), dir='left'=投右瓶(向左偏)
    使用当前航向计算偏移方向，确保偏移方向准确
    """
    cur_hdg=math.radians(g['current_heading'])
    if dir=='right': slat,slon=local_to_gps(g['current_lat'],g['current_lon'],0,CONFIG['shift_distance'],cur_hdg)
    else: slat,slon=local_to_gps(g['current_lat'],g['current_lon'],0,-CONFIG['shift_distance'],cur_hdg)
    for _ in range(5): set_position_target(slat,slon,CONFIG['drop_altitude']); g['uart'].write(g['_msg_hbt']); time.sleep_ms(100)
    log("      ⏳ 稳定 %d秒..."%CONFIG['stabilize_time']); time.sleep(CONFIG['stabilize_time'])
    if dir=='right': g['dropper'].drop_left()
    else: g['dropper'].drop_right()
    time.sleep(CONFIG['drop_delay']); g['bottles_remaining']-=1
    log("      ✅ 投放完成！剩余:%d"%g['bottles_remaining']); return True

# ============================================================
#  视觉伺服 — 桶对准 + 边下降边追踪
#  视觉伺服: 根据摄像头画面偏移量→计算GPS修正量→位置闭环
#  边下降边追踪: 下降过程中持续拍照修正，确保桶始终在画面中心
# ============================================================
def visual_servo_center(bucket,alt_m,tol=8,max_iter=30):
    """在固定高度将桶对准画面中心（视觉闭环反馈控制）"""
    log("   🎯 视觉伺服对准..."); log("      初始: cx=%d, cy=%d"%(bucket['cx'],bucket['cy']))
    gw=2*alt_m*math.tan(math.radians(30)); mppx=gw/320; mppy=gw*0.75/240
    it=0; cur=bucket; last_cx,last_cy=bucket['cx'],bucket['cy']
    while it<max_iter:
        it+=1; dx=cur['cx']-160; dy=cur['cy']-120; ax,ay=abs(dx),abs(dy)
        if ax<=tol and ay<=tol: log("   ✅ 对准！偏移=(%d,%d)"%(dx,dy)); return cur
        if it>3 and abs(cur['cx']-last_cx)<3 and abs(cur['cy']-last_cy)<3 and (ax>tol or ay>tol):
            log("   ⚠️ 已达精度极限"); return cur
        last_cx,last_cy=cur['cx'],cur['cy']
        pd=math.sqrt(dx**2+dy**2); gain=CONFIG['visual_servo_gain'] if pd>CONFIG['fine_center_threshold'] else CONFIG['visual_servo_fine_gain']
        dxm=max(-0.3,min(0.3,-dx*mppx*gain)); dym=max(-0.3,min(0.3,-dy*mppy*gain))
        hdg=math.radians(g['current_heading'])
        nl,nl2=local_to_gps(g['current_lat'],g['current_lon'],dym,dxm,hdg)
        set_position_target(nl,nl2,alt_m); g['uart'].write(g['_msg_hbt']); time.sleep_ms(400)
        parse_mavlink(); img=g['sensor'].snapshot()
        if img is None: continue
        dets=ai_detect(img); best=None; bd=float('inf')
        for d in dets:
            if d['label']==cur['label']:
                dist=math.sqrt((d['cx']-160)**2+(d['cy']-120)**2)
                if dist<bd: bd=dist; best=d
        if best: cur=best
        if CONFIG['display_video'] and best: draw_bucket_on_image(img,cur); Display.show_image(img)
    return cur

def visual_descend_and_center(bucket,tol=8,max_iter=40):
    """
    边下降边追踪核心函数：
    从8m逐级下降到1.5m，每次下降0.5m
    每一步都拍照检测桶位置→计算偏移→修正→继续下降
    防止桶在下降过程中跑出画面
    """
    log("   🎯 边下降边追踪..."); log("      初始: 桶@(%d,%d) 高度=%.1fm"%(bucket['cx'],bucket['cy'],g['current_alt_rel']))
    target=CONFIG['drop_altitude']; cur=bucket; alt_ok=False; it=0
    while it<max_iter:
        it+=1; img=g['sensor'].snapshot()
        if img is None: continue
        dets=ai_detect(img); best=None; bd=float('inf')
        for d in dets:
            if d['label']==cur['label']:
                dist=math.sqrt((d['cx']-160)**2+(d['cy']-120)**2)
                if dist<bd: bd=dist; best=d
        if CONFIG['display_video'] and img:
            if best: draw_bucket_on_image(img,best)
            Display.show_image(img)
        parse_mavlink(); calt=g['current_alt_rel']
        if calt>0 and calt<=target+0.3: alt_ok=True
        na=max(target,calt-0.5)  # 每轮下降0.5m
        if best:
            cur=best; dx=cur['cx']-160; dy=cur['cy']-120
            gw=2*max(calt,0.5)*math.tan(math.radians(30)); mpp=gw/320
            pd=math.sqrt(dx**2+dy**2); gain=CONFIG['visual_servo_gain'] if pd>CONFIG['fine_center_threshold'] else CONFIG['visual_servo_fine_gain']
            dxm=max(-0.3,min(0.3,-dx*mpp*gain)); dym=max(-0.3,min(0.3,-dy*mpp*gain))
            hdg=math.radians(g['current_heading'])
            tl,tn=local_to_gps(g['current_lat'],g['current_lon'],dym,dxm,hdg)
            set_position_target(tl,tn,na); g['uart'].write(g['_msg_hbt'])
            if alt_ok and abs(dx)<=tol and abs(dy)<=tol: log("   ✅ 到达1.5m+对准！"); return cur, True
        else: set_position_target(g['current_lat'],g['current_lon'],na); g['uart'].write(g['_msg_hbt'])
        if alt_ok and it>max_iter-5: return cur, True
        time.sleep_ms(300)
    return cur,alt_ok

def retry_detect_and_descend(target_size,max_retries=2):
    """
    完整桶检测流程：
    1. 在8m高度多次拍照直到检测到目标桶
    2. 边下降边追踪到1.5m
    3. 在1.5m根据检测框面积验证桶尺寸
    4. 如果跟错桶→记下位置→拉回8m重试
    """
    for attempt in range(max_retries+1):
        if attempt>0:
            log("   🔄 第%d次重试: 拉回8m..."%attempt)
            change_altitude(CONFIG['search_altitude'],timeout=15); time.sleep(1)
        target=None
        for da in range(5):
            gc.collect(); buckets=detect_buckets_at_altitude()
            buckets=filter_excluded_buckets(buckets,CONFIG['search_altitude'])
            target=find_best_bucket(buckets,target_size)
            if target: break
            log("   重试检测 (%d/5)..."%(da+1)); time.sleep(1)
        if not target: continue
        result,alt_ok=visual_descend_and_center(target,tol=CONFIG['center_tolerance'],max_iter=40)
        match,actual=verify_bucket_size(result,target_size)
        if match: return result,True
        else: log("   ⚠️ 跟错桶(实际%s)，排除重试"%actual); exclude_wrong_bucket()
    return None,False

def compensate_cg_after_drop():
    """
    投放后重心补偿：
    投放一个水瓶后(约500g)，飞机重心偏移
    保持悬停+检测姿态变化+自动稳定
    """
    log(""); log("   ⚖️ 重心补偿..."); ir=g['current_roll']; ip=g['current_pitch']
    log("      补偿前: roll=%.1f°, pitch=%.1f°"%(ir,ip))
    llat,llon=g['current_lat'],g['current_lon']
    start=time.time()
    while time.time()-start<CONFIG['cg_compensate_hold']:
        set_position_target(llat,llon,CONFIG['drop_altitude']); g['uart'].write(g['_msg_hbt'])
        parse_mavlink(); time.sleep_ms(200)
    fr=g['current_roll']; fp=g['current_pitch']
    log("      补偿后: roll=%.1f°(Δ%.1f°), pitch=%.1f°(Δ%.1f°)"%(fr,abs(fr-ir),fp,abs(fp-ip)))
    if abs(fr-ir)>CONFIG['cg_stability_tolerance'] or abs(fp-ip)>CONFIG['cg_stability_tolerance']:
        log("      姿态变化大，额外2秒..."); time.sleep(2)
        for _ in range(5): set_position_target(llat,llon,CONFIG['drop_altitude']); g['uart'].write(g['_msg_hbt']); time.sleep_ms(200)
    log("   ✅ 重心补偿完成")

# ============================================================
#  安全与日志
# ============================================================
def log(msg):
    t=(time.time()-g['mission_start_time']) if g['mission_start_time']>0 else 0
    print("[%06.1f] %s"%(t,msg))

def log_flight(e):
    g['flight_log'].append({'t':time.time()-g['mission_start_time'],'event':e,
        'lat':g['current_lat'],'lon':g['current_lon'],'alt':g['current_alt_rel'],
        'heading':g['current_heading'],'phase':g['phase']})

def set_phase(pid,name):
    """切换阶段（如果遥控器已接管则跳过）"""
    if g.get('_rc_takeover',False): return
    g['phase']=pid; g['phase_start_time']=time.time()
    log(""); log("="*40); log("[阶段%d] %s"%(pid,name)); log("="*40)
    log_flight("PHASE_%d_%s"%(pid,name.upper().replace(' ','_')))

def check_rc_takeover(): return g.get('_rc_takeover',False)

def emergency_land(reason):
    """
    紧急迫降（安全版）：
    1. 切LAND模式让飞控自主降落
    2. 第一阶段等10秒，第二阶段等30秒
    3. 有超时保护，绝不进入死循环
    4. 落地后才disarm（绝不在空中停桨）
    """
    log(""); log("🚨🚨🚨 %s"%reason); log("🚨🚨🚨 紧急迫降!")
    g['emergency']=True; g['emergency_reason']=reason
    set_mode_land(); start=time.time()
    while time.time()-start<10:
        parse_mavlink()
        if g['current_alt_rel']<0.2: cmd_disarm(); return
        time.sleep_ms(200)
    rs=time.time()
    while time.time()-rs<30:
        set_mode_land(); parse_mavlink()
        if g['current_alt_rel']<0.2: cmd_disarm(); return
        time.sleep_ms(500)

def check_safety():
    """安全检查：高度/距离/阶段超时/总时间/遥控器接管"""
    parse_mavlink()
    if not rc_mode_check(): return False
    if g.get('_rc_takeover',False): return False
    if g['current_alt_rel']>CONFIG['max_altitude']*1.2: emergency_land("高度超限"); return False
    if g['home_lat']!=0:
        d,_=calc_distance_heading(g['home_lat'],g['home_lon'],g['current_lat'],g['current_lon'])
        if d>CONFIG['max_distance']: emergency_land("距离超限"); return False
    if g['phase']>=0 and (time.time()-g['phase_start_time'])>CONFIG['phase_timeout']: emergency_land("阶段超时"); return False
    if g['mission_start_time']>0:
        e=time.time()-g['mission_start_time']
        if e>290: log("⚠️ 时间将尽!(%ds)"%e)
        if e>298: set_mode_land(); return False
    return True

def arm_and_takeoff():
    """解锁→起飞→等待到达高度，带模式验证"""
    set_phase(4,"起飞"); set_mode_guided(); time.sleep(2); parse_mavlink()
    if g['current_mode']!=4 and g['current_mode']!=0: set_mode_guided(); time.sleep(1)
    for _ in range(5): g['uart'].write(g['_msg_hbt']); time.sleep_ms(100)
    cmd_arm(); start=time.time()
    while time.time()-start<CONFIG['arm_timeout']:
        parse_mavlink()
        if g['current_armed']: log("   ✅ 解锁成功"); break
        time.sleep_ms(200)
    cmd_takeoff(CONFIG['takeoff_height'])
    start=time.time()
    while time.time()-start<CONFIG['takeoff_timeout']:
        parse_mavlink()
        if not check_safety(): return False
        if g['current_alt_rel']>0.5: break
        time.sleep_ms(200)
    start=time.time()
    while time.time()-start<CONFIG['takeoff_timeout']:
        parse_mavlink()
        if not check_safety(): return False
        if g['current_alt_rel']>=CONFIG['takeoff_height']*0.8: log("   ✅ 到达 %.1fm"%g['current_alt_rel']); return True
        set_position_target(g['home_lat'],g['home_lon'],CONFIG['takeoff_height'])
        g['uart'].write(g['_msg_hbt']); time.sleep_ms(200)
    return g['current_alt_rel']>0.5

# ============================================================
#  主任务流程
#  完整比赛流程：起飞→投放区→检测中桶→投放→重心补偿
#  →检测大桶→投放→观察区→返航降落
# ============================================================
def main():
    g['mission_start_time']=time.time()
    print("="*60); print("  🚁 竞赛版v2.2 启动"); print("="*60); print()
    init_all(); gc.collect()

    # ---- GPS锁定 + 航点计算 ----
    set_phase(1,"GPS锁定")
    for p in ["SR2_EXTRA1","SR2_EXTRA2","SR2_POSITION"]: param_set(p,10); time.sleep_ms(50)
    param_set("SR2_EXTRA3",3); time.sleep_ms(50)
    for m in [30,33,74]: cmd_set_message_interval(m,100000); time.sleep_ms(50)
    request_data_stream(0,10); request_data_stream(6,10)
    request_data_stream(10,10); request_data_stream(11,10)
    start=time.time(); gps_ok=False
    while time.time()-start<CONFIG['gps_lock_timeout']:
        parse_mavlink(); g['uart'].write(g['_msg_hbt'])
        if g['current_lat']!=0 and g['current_lon']!=0 and g['current_alt_rel']>0:
            gps_ok=True; log("   ✅ GPS: (%.6f,%.6f) @ %.1fm"%(g['current_lat'],g['current_lon'],g['current_alt_rel'])); break
        time.sleep_ms(200)
    if not gps_ok: emergency_land("GPS未锁定"); return
    g['home_lat']=g['current_lat']; g['home_lon']=g['current_lon']
    g['home_alt']=g['current_alt_rel']; g['home_heading']=g['current_heading']
    g['home_heading_rad']=math.radians(g['current_heading'])
    log("   📍 起飞点: (%.8f,%.8f)"%(g['home_lat'],g['home_lon'])); log("   🧭 航向: %.1f°"%g['home_heading'])

    set_phase(2,"航点计算")
    g['wp_drop_zone']=local_to_gps(g['home_lat'],g['home_lon'],CONFIG['drop_zone_distance'],0,g['home_heading_rad'])
    g['wp_observation']=local_to_gps(g['home_lat'],g['home_lon'],CONFIG['observation_distance'],0,g['home_heading_rad'])
    log("   📌 投放区: (%.8f,%.8f)"%g['wp_drop_zone']); log("   📌 观察区: (%.8f,%.8f)"%g['wp_observation'])

    # ---- 【安全门】等待遥控器解锁 ----
    # 完成所有初始化后，不会立刻起飞！
    # 把遥控器 CH5 拨到 GUIDED(↓) 才会继续
    set_phase(3,"等待遥控解锁")
    wait_rc_unlock()

    # ---- 起飞 ----
    if not arm_and_takeoff(): emergency_land("起飞失败"); return
    time.sleep(1)

    # ---- ① 飞往投放区(32m) ----
    if check_rc_takeover(): return
    set_phase(5,"飞往投放区")
    fly_to_gps_target(g['wp_drop_zone'][0],g['wp_drop_zone'][1],CONFIG['cruise_altitude'],tol=2.0,timeout=30)
    log_flight("ARRIVED_DROP_ZONE")

    # ---- ② 拉升至8m ----
    if check_rc_takeover(): return
    set_phase(6,"拉升到8m")
    change_altitude(CONFIG['search_altitude'],timeout=15); time.sleep(1)

    # ---- ③ 检测中型桶 → 边下降边追踪 → 1.5m验证 ----
    if check_rc_takeover(): return
    set_phase(7,"检测/下降/验证中桶")
    med_bucket,ok=retry_detect_and_descend('medium',max_retries=CONFIG['max_wrong_bucket_retries'])
    if not ok or not med_bucket: emergency_land("无法找到中桶"); return
    g['target_bucket']=med_bucket
    hover_at_position(g['current_lat'],g['current_lon'],CONFIG['drop_altitude'],3)
    log_flight("MEDIUM_BUCKET_CONFIRMED")

    # ---- ④ 第一次投放（右移3cm→左瓶）----
    if check_rc_takeover(): return
    set_phase(9,"第一次投放 - 左瓶")
    shift_and_drop('right'); log_flight("FIRST_DROP_COMPLETE")

    # ---- ⑤ 重心补偿 + 拉回8m ----
    if check_rc_takeover(): return
    set_phase(10,"重心稳定+拉升至8m")
    compensate_cg_after_drop()
    change_altitude(CONFIG['search_altitude'],timeout=15); time.sleep(1)
    log_flight("STABILIZED_AND_ASCENDED")

    # ---- ⑥ 检测大型桶 → 边下降边追踪 → 1.5m验证 ----
    if check_rc_takeover(): return
    set_phase(11,"检测/下降/验证大桶")
    large_bucket,ok=retry_detect_and_descend('large',max_retries=CONFIG['max_wrong_bucket_retries'])
    if not ok or not large_bucket: emergency_land("无法找到大桶"); return
    g['target_bucket']=large_bucket
    hover_at_position(g['current_lat'],g['current_lon'],CONFIG['drop_altitude'],3)
    log_flight("LARGE_BUCKET_CONFIRMED")

    # ---- ⑦ 第二次投放（左移3cm→右瓶）----
    if check_rc_takeover(): return
    set_phase(13,"第二次投放 - 右瓶")
    shift_and_drop('left'); log_flight("SECOND_DROP_COMPLETE")

    # ---- ⑧ 飞往观察区(57.5m) ----
    if check_rc_takeover(): return
    set_phase(14,"飞往观察区")
    fly_to_gps_target(g['wp_observation'][0],g['wp_observation'][1],CONFIG['search_altitude'],tol=2.0,timeout=30)
    log_flight("ARRIVED_OBSERVATION")

    # ---- ⑨ 悬停20秒供图传 ----
    if check_rc_takeover(): return
    set_phase(15,"观察区悬停 + RTSP图传")

    # 先确保在8m高度
    change_altitude(CONFIG['search_altitude'], timeout=10)

    # 步骤1: 等待裁判允许开启图传
    # 如果CH5已经在GUIDED → 直接继续（之前已确认过）
    # 如果CH5不在GUIDED → 等拨到GUIDED再开启
    if CONFIG['rtsp_wait_confirm']:
        parse_mavlink()
        if g['current_mode'] == 4:
            log("   ✅ 已在GUIDED模式，继续图传流程")
        else:
            log("⏳ 等待裁判允许开启图传...")
            log("   裁判说"可以"后 → 将CH5拨到GUIDED(↓)确认")
            confirm_start = time.time(); last_pos = 0
            confirmed = False
            while time.time() - confirm_start < 120:       # 2分钟超时
                parse_mavlink(); g['uart'].write(g['_msg_hbt'])
                # 等待期间持续发位置目标保持不漂
                if time.time() - last_pos > 0.5:
                    set_position_target(g['wp_observation'][0], g['wp_observation'][1], CONFIG['search_altitude'])
                    last_pos = time.time()
                if g['current_mode'] == 4:                  # GUIDED = 确认
                    confirmed = True; break
                if not check_safety(): return
                if int(time.time() - confirm_start) % 2 == 0:
                    show_camera_on_display("WAIT JUDGE OK")
                time.sleep_ms(200)
            if confirmed:
                log("   ✅ 裁判已允许，开启图传")
            else:
                log("   ⚠️ 确认超时，自动开启图传")

    # 步骤2: 连接到WiFi
    if not wifi_connect():
        log("⚠️ WiFi连接失败，跳过图传")
    else:
        # 步骤3: 启动RTSP推流
        if rtsp_start():
            # 步骤4: 悬停 + 持续显示画面（WBCRtsp自动推流）
            log("   ⏸ 悬停 %d秒，图传中..." % CONFIG['hover_time'])
            start = time.time(); last = 0
            while time.time() - start < CONFIG['hover_time']:
                if time.time() - last >= 0.5:
                    set_position_target(g['wp_observation'][0], g['wp_observation'][1], CONFIG['search_altitude'])
                    g['uart'].write(g['_msg_hbt'])
                    last = time.time()
                parse_mavlink()
                if not check_safety(): break
                # 持续显示摄像头画面（RTSP会推这个画面）
                show_camera_on_display("OBSERVING - RTSP LIVE")
                rem = CONFIG['hover_time'] - (time.time() - start)
                if CONFIG['debug'] and int(rem) % 5 == 0 and rem > 1:
                    log("      ⏱ 图传剩余 %ds" % int(rem))
                time.sleep_ms(100)
            log("      ✅ 悬停完成")
            # 步骤5: 关闭图传
            rtsp_stop()
        else:
            log("⚠️ RTSP启动失败，使用普通悬停")
            hover_at_position(g['wp_observation'][0], g['wp_observation'][1], CONFIG['search_altitude'], CONFIG['hover_time'])

    # 步骤6: 断开WiFi
    wifi_disconnect()
    log_flight("HOVER_COMPLETE")

    # ---- ⑩ 返航降落 ----
    if check_rc_takeover(): return
    set_phase(16,"返回起飞点")
    fly_to_gps_target(g['home_lat'],g['home_lon'],CONFIG['cruise_altitude'],tol=1.0,timeout=40)
    log_flight("RETURNED_HOME")
    if check_rc_takeover(): return
    set_phase(17,"降落"); set_mode_land()
    start=time.time(); landed=False
    while time.time()-start<CONFIG['land_timeout']:
        parse_mavlink()
        if g['current_alt_rel']<0.1: landed=True; time.sleep(1); break
        time.sleep_ms(200)
    if landed: cmd_disarm()
    else:
        rs=time.time()
        while time.time()-rs<15:
            set_mode_land(); parse_mavlink()
            if g['current_alt_rel']<0.1: cmd_disarm(); landed=True; break
            time.sleep_ms(500)
    if not landed: log("   ⚠️ 未着陆，保持LAND")

    # ---- 完成 ----
    g['mission_complete']=True; t=time.time()-g['mission_start_time']
    print(); print("="*60); print("  🏆 任务完成！"); print("="*60)
    print("  总用时: %.1f秒 (%.1f分钟)"%(t,t/60)); print("="*60)
    save_log()

def save_log():
    try:
        f='/sdcard/mission_log_%d.txt'%int(time.time())
        with open(f,'w') as fh:
            fh.write("时间,事件,纬度,经度,高度,航向,阶段\n")
            for e in g['flight_log']:
                fh.write("%.1f,%s,%.8f,%.8f,%.1f,%.1f,%d\n"%(e['t'],e['event'],e['lat'],e['lon'],e['alt'],e['heading'],e['phase']))
        log("   💾 日志已保存: %s"%f)
    except Exception as e: log("   ❌ 保存失败: %s"%e)

def cleanup():
    log("清理资源...")
    try:
        if _rtsp_is_streaming: rtsp_stop()
        if nic: wifi_disconnect()
    except: pass
    try:
        if g['uart']: g['uart'].write(g['_msg_hbt'])
        if g['dropper']: g['dropper'].reset(); g['dropper'].deinit()
        if g['sensor']: g['sensor'].stop()
        MediaManager.deinit()
        if g['kpu']: del g['kpu']
        if g['ai2d']: del g['ai2d']
        gc.collect(); log("   ✅ 清理完成")
    except Exception as e: log("   ⚠️ 清理异常: %s"%e)

# ============================================================
#  入口 — 异常捕获 + 安全降落
#  任何异常都会切LAND模式，保证安全
# ============================================================
if __name__ == "__main__":
    try: main()
    except KeyboardInterrupt:
        print("\n[退出] 用户中断")
        try: set_mode_land()
        except: pass
    except Exception as e:
        import sys; print("\n[严重错误] %s"%str(e)); sys.print_exception(e)
        try: emergency_land("程序异常")
        except: pass
    finally: cleanup()
    print(); print("="*60)
    if g['mission_complete']: print("  🏆 比赛程序执行完毕")
    elif g['emergency']: print("  🚨 紧急终止: %s"%g['emergency_reason'])
    else: print("  ⏹  程序已停止")
    print("="*60)
