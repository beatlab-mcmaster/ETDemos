from concurrent.futures import ProcessPoolExecutor
from pupil_labs.realtime_api.simple import Device
import csv
import os

def device_properties(device: Device):
    return f"""Device {device.phone_name} 
    ip           : {device.phone_ip} 
    id           : {device.phone_id} 
    battery      : {device.battery_state}({device.battery_level_percent})
    memory state : {device.memory_state}({device.memory_num_free_bytes} free bytes)
    glasses ver. : {device.version_glasses}
    glasses sno. : {device.serial_number_glasses}
    scenecam sno.: {device.serial_number_scene_cam}"""

def stream_from_device(args):
    device = Device(args["device_ip"], 8080)
    print("receiving gaze for device: ", device_properties(device))

    device_op_path = os.path.join(args["output_dir"], args["device_ip"])
    os.makedirs(device_op_path)

    csv_filename = f"{device_op_path}/gaze_data.csv"
    with open(csv_filename, mode='w', newline='') as csvfile:
        csv_writer = csv.writer(csvfile)
        # Write header
        csv_writer.writerow([
            "timestamp_unix_seconds", "x", "y", "pupil_diameter_left",
            "eyeball_center_left_x", "eyeball_center_left_y", "eyeball_center_left_z",
            "optical_axis_left_x", "optical_axis_left_y", "optical_axis_left_z",
            "pupil_diameter_right", "eyeball_center_right_x", "eyeball_center_right_y",
            "eyeball_center_right_z", "optical_axis_right_x", "optical_axis_right_y",
            "optical_axis_right_z", "worn"
        ])

        while True:
            try:
                gaze_data = device.receive_gaze_datum()

                # Write gaze data to CSV
                csv_writer.writerow([
                    gaze_data.timestamp_unix_seconds, gaze_data.x, gaze_data.y, gaze_data.pupil_diameter_left,
                    gaze_data.eyeball_center_left_x, gaze_data.eyeball_center_left_y, gaze_data.eyeball_center_left_z,
                    gaze_data.optical_axis_left_x, gaze_data.optical_axis_left_y, gaze_data.optical_axis_left_z,
                    gaze_data.pupil_diameter_right, gaze_data.eyeball_center_right_x, gaze_data.eyeball_center_right_y,
                    gaze_data.eyeball_center_right_z, gaze_data.optical_axis_right_x, gaze_data.optical_axis_right_y,
                    gaze_data.optical_axis_right_z, gaze_data.worn
                ])
            except Exception as e:
                print(args["device_ip"], 'close error:', e)
                device.close()
            except KeyboardInterrupt:
                device.close()

if __name__ == '__main__':
	
    network_id = input("Enter network id: ")

    device_ids = input("Input device ids/numbers (as list of ints)")
    assert type(eval(device_ids))==list, "Incorrect input provided"

    output_dir = input("Input path for output dir: ")

    args = []
    for i,id_ in enumerate(eval(device_ids)):
        args.append({"device_ip": f"{network_id}.{id_+100}",
            "output_dir": output_dir
        })

    # Start streaming from each device on a separate process
    with ProcessPoolExecutor() as executor:
        futures = executor.map(stream_from_device, args)