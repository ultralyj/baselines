#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
文件名: robotiq.py
日期: 2026-05-31
作者: Yijie Luo, Guanghui Qin
描述: Robotiq 2F-85 Python driver for direct PC connection via USB-RS485.

适用连接方式：
    PC USB口
        ↓
    USB-RS485 转接器
        ↓
    Robotiq 2F-85

默认 Robotiq 2F Modbus RTU 参数：
    baudrate = 115200
    data bits = 8
    parity = N
    stop bits = 1
    slave id = 9

依赖：
    pip install pymodbus pyserial
"""

import time
import math
import threading
from dataclasses import dataclass
from typing import List, Optional


try:
    from pymodbus.client import ModbusSerialClient
except ImportError:
    from pymodbus.client.sync import ModbusSerialClient


@dataclass
class GripperStatus:
    activated: bool
    go_to: bool
    status: int
    object_status: int
    fault: int
    requested_position: int
    position: int
    current: int
    raw_bytes: List[int]

    @property
    def is_ready(self) -> bool:
        return self.activated and self.status == 3

    @property
    def is_moving(self) -> bool:
        return self.object_status == 0

    @property
    def reached_position(self) -> bool:
        return self.object_status == 3

    @property
    def stopped_due_to_contact(self) -> bool:
        return self.object_status in (1, 2)


class Robotiq2F85:
    """
    Robotiq 2F-85 gripper driver using Modbus RTU.

    position:
        0   = fully open
        255 = fully closed

    speed:
        0   = minimum speed
        255 = maximum speed

    force:
        0   = minimum force
        255 = maximum force
    """

    OUTPUT_REG = 0x03E8
    INPUT_REG = 0x07D0

    MAX_WIDTH_MM = 85.0

    def __init__(
        self,
        port: str,
        slave_id: int = 9,
        baudrate: int = 115200,
        timeout: float = 0.5,
    ):
        self.port = port
        self.slave_id = slave_id
        self.baudrate = baudrate
        self.timeout = timeout

        self.client = self._create_client()

        # 后台控制线程相关变量
        self._thread: Optional[threading.Thread] = None
        self._thread_running = threading.Event()
        self._cmd_lock = threading.Lock()

        self._target_position = 0
        self._target_speed = 255
        self._target_force = 100
        self._target_valid = False

        self._last_sent_position = None
        self._last_sent_speed = None
        self._last_sent_force = None

        self._latest_status: Optional[GripperStatus] = None
        self._latest_error: Optional[Exception] = None

    def _create_client(self):
        """
        兼容不同版本 pymodbus。
        """
        try:
            from pymodbus import FramerType

            return ModbusSerialClient(
                port=self.port,
                framer=FramerType.RTU,
                baudrate=self.baudrate,
                bytesize=8,
                parity="N",
                stopbits=1,
                timeout=self.timeout,
            )
        except Exception:
            try:
                return ModbusSerialClient(
                    port=self.port,
                    framer="rtu",
                    baudrate=self.baudrate,
                    bytesize=8,
                    parity="N",
                    stopbits=1,
                    timeout=self.timeout,
                )
            except TypeError:
                return ModbusSerialClient(
                    method="rtu",
                    port=self.port,
                    baudrate=self.baudrate,
                    bytesize=8,
                    parity="N",
                    stopbits=1,
                    timeout=self.timeout,
                )

    def connect(self):
        ok = self.client.connect()
        if not ok:
            raise ConnectionError(f"Cannot open serial port: {self.port}")
        return True

    def close_port(self):
        self.stop_control_thread()
        self.client.close()

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close_port()

    def _call_modbus(self, func, *args, **kwargs):
        """
        兼容 pymodbus 不同版本：
            pymodbus 2.x 常用 unit=
            pymodbus 3.x 常用 slave=
        """
        for key in ("slave", "unit", "device_id"):
            try:
                return func(*args, **kwargs, **{key: self.slave_id})
            except TypeError:
                continue

        return func(*args, **kwargs)

    @staticmethod
    def _check_byte(value: int, name: str = "value") -> int:
        value = int(value)

        if value < 0:
            value = 0

        if value > 255:
            value = 255

        return value

    @staticmethod
    def _bytes_to_registers(data: List[int]) -> List[int]:
        """
        6 个 command byte 转成 3 个 16-bit register。
        Robotiq 使用高字节在前。
        """
        if len(data) != 6:
            raise ValueError("Command must contain exactly 6 bytes.")

        return [
            (data[0] << 8) | data[1],
            (data[2] << 8) | data[3],
            (data[4] << 8) | data[5],
        ]

    @staticmethod
    def _registers_to_bytes(registers: List[int]) -> List[int]:
        data = []

        for reg in registers:
            data.append((reg >> 8) & 0xFF)
            data.append(reg & 0xFF)

        return data

    def _write_command_bytes(self, data: List[int]):
        registers = self._bytes_to_registers(data)

        result = self._call_modbus(
            self.client.write_registers,
            self.OUTPUT_REG,
            registers,
        )

        if result is None:
            raise RuntimeError("No response from gripper.")

        if hasattr(result, "isError") and result.isError():
            raise RuntimeError(f"Modbus write error: {result}")

        return result

    def reset(self):
        """
        复位夹爪激活状态。
        """
        self._write_command_bytes([0x00, 0x00, 0x00, 0x00, 0x00, 0x00])
        time.sleep(0.2)

    def activate(self, timeout: float = 10.0):
        """
        激活夹爪。
        """
        self.reset()

        # byte0 = 0x01 表示 rACT = 1
        self._write_command_bytes([0x01, 0x00, 0x00, 0x00, 0x00, 0x00])

        t0 = time.time()

        while time.time() - t0 < timeout:
            status = self.get_status()

            if status.is_ready:
                return True

            time.sleep(0.1)

        raise TimeoutError("Gripper activation timeout.")

    def get_status(self) -> GripperStatus:
        """
        读取夹爪状态。

        input byte:
            byte0:
                bit 0     gACT
                bit 3     gGTO
                bit 4-5   gSTA
                bit 6-7   gOBJ

            byte2:
                gFLT

            byte3:
                gPR

            byte4:
                gPO

            byte5:
                gCU
        """
        result = self._call_modbus(
            self.client.read_input_registers,
            self.INPUT_REG,
            count=3,
        )

        if result is None or (hasattr(result, "isError") and result.isError()):
            result = self._call_modbus(
                self.client.read_holding_registers,
                self.INPUT_REG,
                count=3,
            )

        if result is None:
            raise RuntimeError("No response from gripper.")

        if hasattr(result, "isError") and result.isError():
            raise RuntimeError(f"Modbus read error: {result}")

        registers = result.registers
        data = self._registers_to_bytes(registers)

        byte0 = data[0]

        gACT = bool(byte0 & 0x01)
        gGTO = bool((byte0 >> 3) & 0x01)
        gSTA = (byte0 >> 4) & 0x03
        gOBJ = (byte0 >> 6) & 0x03

        gFLT = data[2]
        gPR = data[3]
        gPO = data[4]
        gCU = data[5]

        return GripperStatus(
            activated=gACT,
            go_to=gGTO,
            status=gSTA,
            object_status=gOBJ,
            fault=gFLT,
            requested_position=gPR,
            position=gPO,
            current=gCU,
            raw_bytes=data,
        )

    def _send_motion_command(self, position: int, speed: int, force: int):
        """
        发送一次运动指令，不等待运动完成。

        正确 Robotiq 2F-85 输出字节顺序：

            byte0: rACT / rGTO / rATR
            byte1: reserved
            byte2: reserved
            byte3: rPR, position
            byte4: rSP, speed
            byte5: rFR, force

        所以 command 必须是：

            [0x09, 0x00, 0x00, position, speed, force]
        """
        position = self._check_byte(position, "position")
        speed = self._check_byte(speed, "speed")
        force = self._check_byte(force, "force")

        command = [
            0x09,       # rACT=1, rGTO=1
            0x00,       # reserved
            0x00,       # reserved
            position,   # rPR
            speed,      # rSP
            force,      # rFR
        ]

        self._write_command_bytes(command)

    def move(
        self,
        position: int,
        speed: int = 255,
        force: int = 150,
        wait: bool = True,
        timeout: float = 5.0,
    ) -> GripperStatus:
        """
        阻塞式移动。

        position:
            0   fully open
            255 fully closed
        """
        position = self._check_byte(position, "position")
        speed = self._check_byte(speed, "speed")
        force = self._check_byte(force, "force")

        self._send_motion_command(position, speed, force)

        if not wait:
            return self.get_status()

        t0 = time.time()

        while time.time() - t0 < timeout:
            status = self.get_status()

            if status.fault not in (0x00, 0x05):
                raise RuntimeError(
                    f"Gripper fault: 0x{status.fault:02X}, raw={status.raw_bytes}"
                )

            if not status.is_moving:
                return status

            time.sleep(0.05)

        raise TimeoutError("Gripper movement timeout.")

    def open(self, speed: int = 255, force: int = 100, wait: bool = True):
        return self.move(position=0, speed=speed, force=force, wait=wait)

    def close(self, speed: int = 255, force: int = 150, wait: bool = True):
        return self.move(position=255, speed=speed, force=force, wait=wait)

    def move_mm(
        self,
        width_mm: float,
        speed: int = 255,
        force: int = 150,
        wait: bool = True,
    ):
        """
        按开口宽度移动。

        width_mm:
            85 mm 约等于完全打开
            0 mm 约等于完全闭合
        """
        width_mm = float(width_mm)
        width_mm = max(0.0, min(self.MAX_WIDTH_MM, width_mm))

        position = int(round((self.MAX_WIDTH_MM - width_mm) / self.MAX_WIDTH_MM * 255))

        return self.move(
            position=position,
            speed=speed,
            force=force,
            wait=wait,
        )

    def get_width_mm(self) -> float:
        """
        根据当前 position 估算开口宽度。
        """
        status = self.get_status()
        width = self.MAX_WIDTH_MM * (1.0 - status.position / 255.0)

        return width

    # -------------------------------------------------------------------------
    # 后台非阻塞控制线程
    # -------------------------------------------------------------------------

    def start_control_thread(
        self,
        frequency: float = 30.0,
        send_if_same: bool = False,
        min_position_delta: int = 1,
        read_status: bool = True,
    ):
        """
        启动后台控制线程。

        外部高频控制循环不要直接调用 move/open/close，
        而是调用 set_target_position 或 set_target_width_mm。

        参数：
            frequency:
                后台线程实际发送 Modbus 指令的频率。
                建议 20~50 Hz，不建议太高。

            send_if_same:
                True  表示每个周期都发送当前目标；
                False 表示目标变化后才发送。

            min_position_delta:
                位置变化超过多少才重新发送。

            read_status:
                是否在后台线程中读取状态。
        """
        if self._thread is not None and self._thread.is_alive():
            return

        self._thread_running.set()

        self._thread = threading.Thread(
            target=self._control_loop,
            args=(frequency, send_if_same, min_position_delta, read_status),
            daemon=True,
        )

        self._thread.start()

    def stop_control_thread(self):
        """
        停止后台控制线程。
        """
        self._thread_running.clear()

        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def _control_loop(
        self,
        frequency: float,
        send_if_same: bool,
        min_position_delta: int,
        read_status: bool,
    ):
        period = 1.0 / max(float(frequency), 1.0)

        while self._thread_running.is_set():
            t0 = time.time()

            try:
                with self._cmd_lock:
                    valid = self._target_valid
                    position = self._target_position
                    speed = self._target_speed
                    force = self._target_force

                if valid:
                    should_send = send_if_same

                    if self._last_sent_position is None:
                        should_send = True
                    else:
                        if abs(position - self._last_sent_position) >= min_position_delta:
                            should_send = True

                        if speed != self._last_sent_speed:
                            should_send = True

                        if force != self._last_sent_force:
                            should_send = True

                    if should_send:
                        self._send_motion_command(position, speed, force)

                        self._last_sent_position = position
                        self._last_sent_speed = speed
                        self._last_sent_force = force

                if read_status:
                    self._latest_status = self.get_status()

                self._latest_error = None

            except Exception as e:
                self._latest_error = e

            elapsed = time.time() - t0
            sleep_time = period - elapsed

            if sleep_time > 0:
                time.sleep(sleep_time)

    def set_target_position(
        self,
        position: int,
        speed: int = 255,
        force: int = 100,
    ):
        """
        非阻塞更新目标位置。

        这个函数不会直接访问串口，只是更新缓存，
        所以可以放在外部高频控制循环中调用。
        """
        position = self._check_byte(position, "position")
        speed = self._check_byte(speed, "speed")
        force = self._check_byte(force, "force")

        with self._cmd_lock:
            self._target_position = position
            self._target_speed = speed
            self._target_force = force
            self._target_valid = True

    def set_target_width_mm(
        self,
        width_mm: float,
        speed: int = 255,
        force: int = 100,
    ):
        """
        非阻塞更新目标开口宽度。
        """
        width_mm = float(width_mm)
        width_mm = max(0.0, min(self.MAX_WIDTH_MM, width_mm))

        position = int(round((self.MAX_WIDTH_MM - width_mm) / self.MAX_WIDTH_MM * 255))

        self.set_target_position(
            position=position,
            speed=speed,
            force=force,
        )

    def open_async(self, speed: int = 255, force: int = 100):
        """
        非阻塞打开。
        """
        self.set_target_position(
            position=0,
            speed=speed,
            force=force,
        )

    def close_async(self, speed: int = 255, force: int = 150):
        """
        非阻塞闭合。
        """
        self.set_target_position(
            position=255,
            speed=speed,
            force=force,
        )

    def get_latest_status(self) -> Optional[GripperStatus]:
        """
        获取后台线程最近一次读取的状态。
        """
        return self._latest_status

    def get_latest_error(self) -> Optional[Exception]:
        """
        获取后台线程最近一次异常。
        """
        return self._latest_error


# -----------------------------------------------------------------------------
# 命令行测试
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    
    with Robotiq2F85(port="/dev/tty.robotiq", slave_id=9) as gripper:
        gripper.activate()
           