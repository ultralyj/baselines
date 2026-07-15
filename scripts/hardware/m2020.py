import time
import threading
import logging
from typing import Optional, Dict, List, Tuple, Any

import serial


logger = logging.getLogger(__name__)


class M2020EliteTactileSensor:
    """
    M2020_elite 触觉传感器驱动类

    功能：
    1. 串口初始化与连接
    2. 后台线程异步读取合力与分布力
    3. 最新数据缓存
    4. 标定接口
    5. 停止线程、关闭串口等资源释放
    """

    BAUDRATE = 921600

    MODEL = "M2020_elite"

    RESULTANT_FORCE_LENGTH = 3
    DISTRIBUTED_FORCE_LENGTH = 27

    RESPONSE_HEADER_LENGTH = 14

    def __init__(
        self,
        port: str,
        module_id: int = 0x00,
        auto_start: bool = True,
        read_interval: float = 0.005,
        timeout: float = 0.5,
        write_timeout: float = 0.5,
        inter_byte_timeout: float = 0.5,
    ):
        """
        Parameters
        ----------
        port:
            串口号，例如 "COM3" 或 "/dev/ttyUSB0"

        module_id:
            模组号，默认 0x00。
            设备地址 = 模组号 + 1。

        auto_start:
            初始化后是否自动启动后台采集线程。

        read_interval:
            后台线程每轮读取间隔，单位秒。

        timeout:
            串口读取超时。

        write_timeout:
            串口写入超时。

        inter_byte_timeout:
            串口字节间隔超时。
        """
        self.port = port
        self.module_id = module_id
        self.device_addr = module_id + 1

        self.read_interval = read_interval

        self._serial: Optional[serial.Serial] = None

        self._running = False
        self._thread: Optional[threading.Thread] = None

        self._serial_lock = threading.Lock()
        self._cache_lock = threading.Lock()

        self._latest_resultant_force: Optional[Dict[str, Any]] = None
        self._latest_distributed_force: Optional[List[Dict[str, Any]]] = None

        self._frame_sequence: Optional[int] = None
        self._last_update_time: Optional[float] = None
        self._last_error: Optional[str] = None

        self._connect(
            timeout=timeout,
            write_timeout=write_timeout,
            inter_byte_timeout=inter_byte_timeout,
        )

        if auto_start:
            self.start()

    # ------------------------------------------------------------------
    # 串口连接与基础状态
    # ------------------------------------------------------------------

    def _connect(
        self,
        timeout: float,
        write_timeout: float,
        inter_byte_timeout: float,
    ) -> None:
        """打开串口连接。"""

        self._serial = serial.Serial(
            port=self.port,
            baudrate=self.BAUDRATE,
            bytesize=serial.EIGHTBITS,
            parity=serial.PARITY_NONE,
            stopbits=serial.STOPBITS_ONE,
            timeout=timeout,
            write_timeout=write_timeout,
            inter_byte_timeout=inter_byte_timeout,
            xonxoff=False,
            rtscts=False,
        )

        if not self._serial.is_open:
            raise RuntimeError(f"串口打开失败: {self.port}")

        logger.info(
            "M2020_elite connected: port=%s, baudrate=%d, device_addr=0x%02X",
            self.port,
            self.BAUDRATE,
            self.device_addr,
        )

    @property
    def is_connected(self) -> bool:
        return self._serial is not None and self._serial.is_open

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def last_error(self) -> Optional[str]:
        return self._last_error

    @property
    def last_update_time(self) -> Optional[float]:
        return self._last_update_time

    # ------------------------------------------------------------------
    # 命令帧生成
    # ------------------------------------------------------------------

    @staticmethod
    def _calculate_lrc(data: bytes) -> int:
        """
        计算 LRC 校验。

        原代码逻辑：
        lrc = 0
        for byte in data:
            lrc = (lrc + byte) & 0xFF
        lrc = ((~lrc) + 1) & 0xFF
        """

        lrc = 0
        for byte in data:
            lrc = (lrc + byte) & 0xFF
        return ((~lrc) + 1) & 0xFF

    def _build_frame(self, frame_without_lrc: str) -> bytes:
        """
        根据十六进制字符串生成带 LRC 的命令帧。

        Example
        -------
        "55 AA 09 00 01 00 FB F0 03 00 00 03 00"
        """

        frame_hex = frame_without_lrc.replace(" ", "")
        frame_bytes = bytes.fromhex(frame_hex)
        lrc = self._calculate_lrc(frame_bytes)
        return bytes.fromhex(frame_hex + f"{lrc:02X}")

    def _get_resultant_force_command(self) -> bytes:
        """
        合力命令帧：

        55 AA 09 00 [设备地址] 00 FB F0 03 00 00 03 00 [LRC]
        """

        frame = (
            f"55 AA 09 00 {self.device_addr:02X} 00 "
            f"FB F0 03 00 00 "
            f"{self.RESULTANT_FORCE_LENGTH:02X} 00"
        )
        return self._build_frame(frame)

    def _get_distributed_force_command(self) -> bytes:
        """
        分布力命令帧：

        55 AA 09 00 [设备地址] 00 FB 0E 04 00 00 [长度低8位] [长度高8位] [LRC]
        """

        length = self.DISTRIBUTED_FORCE_LENGTH
        len_low = length & 0xFF
        len_high = (length >> 8) & 0xFF

        frame = (
            f"55 AA 09 00 {self.device_addr:02X} 00 "
            f"FB 0E 04 00 00 "
            f"{len_low:02X} {len_high:02X}"
        )
        return self._build_frame(frame)

    def _get_calibration_command(self) -> bytes:
        """
        标定命令帧：

        55 AA 0A 00 [设备地址] 00 79 03 00 00 00 01 00 01 [LRC]
        """

        frame = (
            f"55 AA 0A 00 {self.device_addr:02X} 00 "
            f"79 03 00 00 00 01 00 01"
        )
        return self._build_frame(frame)

    # ------------------------------------------------------------------
    # 串口收发
    # ------------------------------------------------------------------

    def _send_command_and_read(
        self,
        command: bytes,
        expected_payload_length: int,
        timeout: float = 0.2,
    ) -> Optional[bytes]:
        """
        发送命令并读取响应。

        返回完整响应帧。
        """

        if not self.is_connected:
            self._last_error = "串口未连接"
            return None

        expected_total_length = self.RESPONSE_HEADER_LENGTH + expected_payload_length

        with self._serial_lock:
            assert self._serial is not None

            self._serial.reset_input_buffer()
            self._serial.write(command)

            response = b""
            start_time = time.time()

            while time.time() - start_time < timeout:
                waiting = self._serial.in_waiting
                if waiting > 0:
                    response += self._serial.read(waiting)

                    if len(response) >= expected_total_length:
                        break

                time.sleep(0.0001)

            if not response:
                self._last_error = "未收到传感器响应"
                return None

            return response

    # ------------------------------------------------------------------
    # 数据解析
    # ------------------------------------------------------------------

    @staticmethod
    def _to_signed_u8(value: int) -> int:
        return value if value <= 127 else value - 256

    def _parse_force_3bytes(self, data: bytes) -> Dict[str, Any]:
        """
        解析 3 字节力数据。

        byte0 -> X，有符号，单位 0.1 N
        byte1 -> Y，有符号，单位 0.1 N
        byte2 -> Z，无符号，单位 0.1 N
        """

        if len(data) != 3:
            raise ValueError(f"力数据长度错误，期望 3 字节，实际 {len(data)} 字节")

        byte_x, byte_y, byte_z = data[0], data[1], data[2]

        x_raw = self._to_signed_u8(byte_x)
        y_raw = self._to_signed_u8(byte_y)
        z_raw = byte_z

        return {
            "raw": (byte_x, byte_y, byte_z),
            "parsed": (x_raw, y_raw, z_raw),
            "force_N": (
                x_raw * 0.1,
                y_raw * 0.1,
                z_raw * 0.1,
            ),
        }

    def _parse_resultant_force_payload(self, payload: bytes) -> Optional[Dict[str, Any]]:
        if len(payload) < self.RESULTANT_FORCE_LENGTH:
            self._last_error = (
                f"合力数据长度不足，期望 {self.RESULTANT_FORCE_LENGTH} 字节，"
                f"实际 {len(payload)} 字节"
            )
            return None

        return self._parse_force_3bytes(payload[: self.RESULTANT_FORCE_LENGTH])

    def _parse_distributed_force_payload(self, payload: bytes) -> Optional[List[Dict[str, Any]]]:
        if len(payload) < self.DISTRIBUTED_FORCE_LENGTH:
            self._last_error = (
                f"分布力数据长度不足，期望 {self.DISTRIBUTED_FORCE_LENGTH} 字节，"
                f"实际 {len(payload)} 字节"
            )
            return None

        payload = payload[: self.DISTRIBUTED_FORCE_LENGTH]

        points: List[Dict[str, Any]] = []
        point_count = self.DISTRIBUTED_FORCE_LENGTH // 3

        for i in range(point_count):
            point_data = payload[i * 3: i * 3 + 3]
            force = self._parse_force_3bytes(point_data)
            force["index"] = i
            points.append(force)

        return points

    @staticmethod
    def _extract_payload(response: bytes, payload_length: int) -> Optional[bytes]:
        """
        从完整响应帧中截取 payload。

        原始 UI 代码中使用 response[14:14+len]。
        """

        start = M2020EliteTactileSensor.RESPONSE_HEADER_LENGTH
        end = start + payload_length

        if len(response) < end:
            return None

        return response[start:end]

    # ------------------------------------------------------------------
    # 后台采集线程
    # ------------------------------------------------------------------

    def start(self) -> None:
        """启动后台异步采集线程。"""

        if self._running:
            return

        if not self.is_connected:
            raise RuntimeError("串口未连接，无法启动采集线程")

        self._running = True
        self._thread = threading.Thread(
            target=self._read_loop,
            name="M2020EliteReadThread",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        """停止后台采集线程。"""

        self._running = False

        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)

        self._thread = None

    def _read_loop(self) -> None:
        """后台线程循环读取合力和分布力。"""

        while self._running:
            self._read_once()
            time.sleep(self.read_interval)

    def _read_once(self) -> None:
        """执行一次完整采集：先读合力，再读分布力。"""

        resultant = None
        resultant_response = self._send_command_and_read(
            command=self._get_resultant_force_command(),
            expected_payload_length=self.RESULTANT_FORCE_LENGTH,
        )

        if resultant_response:
            payload = self._extract_payload(
                resultant_response,
                self.RESULTANT_FORCE_LENGTH,
            )
            if payload is not None:
                resultant = self._parse_resultant_force_payload(payload)

        distributed = None
        distributed_response = self._send_command_and_read(
            command=self._get_distributed_force_command(),
            expected_payload_length=self.DISTRIBUTED_FORCE_LENGTH,
        )

        if distributed_response:
            payload = self._extract_payload(
                distributed_response,
                self.DISTRIBUTED_FORCE_LENGTH,
            )
            if payload is not None:
                distributed = self._parse_distributed_force_payload(payload)

        if resultant is None or distributed is None:
            return

        with self._cache_lock:
            self._latest_resultant_force = resultant
            self._latest_distributed_force = distributed
            self._frame_sequence = 1 if self._frame_sequence is None else self._frame_sequence + 1
            self._last_update_time = time.time()

    # ------------------------------------------------------------------
    # 对外读取缓存接口
    # ------------------------------------------------------------------

    def get_resultant_force(self) -> Optional[Dict[str, Any]]:
        """
        获取最新合力缓存。

        Returns
        -------
        None:
            尚未读取到有效数据。

        Dict:
            {
                "raw": (byte_x, byte_y, byte_z),
                "parsed": (x_raw, y_raw, z_raw),
                "force_N": (fx, fy, fz)
            }
        """

        with self._cache_lock:
            if self._latest_resultant_force is None:
                return None
            return dict(self._latest_resultant_force)

    def get_distributed_force(self) -> Optional[List[Dict[str, Any]]]:
        """
        获取最新分布力缓存。

        M2020_elite 分布力长度为 27 字节，所以共有 9 个三维测点。
        """

        with self._cache_lock:
            if self._latest_distributed_force is None:
                return None
            return [dict(point) for point in self._latest_distributed_force]

    def get_latest(self) -> Dict[str, Any]:
        """
        一次性获取最新合力、分布力和状态。
        """

        with self._cache_lock:
            resultant = (
                dict(self._latest_resultant_force)
                if self._latest_resultant_force is not None
                else None
            )
            distributed = (
                [dict(point) for point in self._latest_distributed_force]
                if self._latest_distributed_force is not None
                else None
            )

            return {
                "model": self.MODEL,
                "resultant_force": resultant,
                "distributed_force": distributed,
                "frame_sequence": self._frame_sequence,
                "last_update_time": self._last_update_time,
                "last_error": self._last_error,
            }

    # ------------------------------------------------------------------
    # 标定接口
    # ------------------------------------------------------------------

    def calibrate(self, stop_temporarily: bool = False) -> bool:
        """
        传感器标定。

        Parameters
        ----------
        stop_temporarily:
            是否在标定前临时停止后台线程。
            默认 False，因为串口锁已经能保证标定命令和采集命令不会同时写串口。
            如果设备对标定时序比较敏感，可以设为 True。

        Returns
        -------
        bool:
            True 表示收到看起来正确的标定响应。
        """

        was_running = self._running

        if stop_temporarily and was_running:
            self.stop()

        try:
            response = self._send_command_and_read(
                command=self._get_calibration_command(),
                expected_payload_length=0,
                timeout=0.3,
            )

            if not response:
                self._last_error = "标定失败：无响应"
                return False

            # 原始代码判断 response[:2].hex() == "aa55"
            if response[:2].hex().lower() == "aa55":
                self._last_error = None
                return True

            self._last_error = f"标定响应帧头错误: {response[:2].hex()}"
            return False

        finally:
            if stop_temporarily and was_running:
                self.start()

    # ------------------------------------------------------------------
    # 资源释放
    # ------------------------------------------------------------------

    def close(self) -> None:
        """停止线程并关闭串口。"""

        self.stop()

        with self._serial_lock:
            if self._serial is not None and self._serial.is_open:
                self._serial.close()

        logger.info("M2020_elite closed")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

if __name__ == "__main__":
    sensor = M2020EliteTactileSensor(
        port="/dev/tty.m2020_r",
        module_id=0,
        auto_start=True,
    )
    
    sensor_l = M2020EliteTactileSensor(
            port="/dev/tty.m2020_r",
            module_id=0,
            auto_start=True,
        )
    sensor.calibrate()

    try:
        time.sleep(0.2)
        while(1):
            resultant = sensor.get_resultant_force()
            distributed = sensor.get_distributed_force()
            # if distributed is not None:
            #     for point in distributed:
            #         print(
            #             f"测点 {point['index']:02d}: "
            #             f"Fx={point['force_N'][0]:.1f} N, "
            #             f"Fy={point['force_N'][1]:.1f} N, "
            #             f"Fz={point['force_N'][2]:.1f} N"
            #         )
            print("合力:", resultant['force_N'] if resultant else None)
            time.sleep(0.02)

    finally:
        sensor.close()
