import os
import numpy as np
import pydicom
import pandas as pd
from bs4 import BeautifulSoup
import mysql.connector
import sys
import shutil

# Clean data and load into database, also move image into folder for training
class Data_prepartion():
    def __init__(self):
        pass

    # load XML data and extract nodule information
    def load_lidc_idri_xml_data(self, data_dir):
        # Initialize lists to store data
        nodules = []
        i = 0

        # Loop through each patient's directory
        for root, dirs, files in os.walk(data_dir):
            parts = root.split(os.sep)
            patient_id = None
            for p in parts:
                if p.startswith("LIDC-IDRI-"):
                    patient_id = p
                    break 
            for file in files:
                # find the file with .xml extension
                if file.endswith('.xml'):
                    xml_path = os.path.join(root, file)

                    with open(xml_path, "r") as f:
                        soup = BeautifulSoup(f, "xml")

                    sessions = soup.find_all("readingSession")

                    for session in sessions:
                        # LIDC sessions typically contain multiple unblindedReadNodule blocks.
                        for nodule in session.find_all("unblindedReadNodule"):
                            nodule_id_elem = nodule.find("noduleID")
                            # malignancy lives under characteristics for unblindedReadNodule
                            malignancy_elem = nodule.find("malignancy")

                            if not patient_id:
                                continue
                            if nodule_id_elem is None or malignancy_elem is None:
                                continue
                            
                            # save the data into dict
                            nodules.append(
                                {
                                    "patient_id": str(patient_id).strip(),
                                    "nodule_id": nodule_id_elem.get_text(strip=True),
                                    "maliganancy": malignancy_elem.get_text(strip=True),
                                }
                            )
        return nodules

    # 
    # def aggregate_patient_labels(self, nodules, method="max", malignant_threshold=4):
    #     """Aggregate nodule-level malignancy into a patient-level label.

    #     method:
    #       - 'max': patient_malignancy = max(malignancy over nodules)
    #       - 'binary': label = 1 if max >= malignanlabels_to_delete=2t_threshold else 0
    #     """
    #     df = pd.DataFrame(nodules)
    #     if df.empty:
    #         return df
    #     df["maliganancy"] = pd.to_numeric(df["maliganancy"], errors="coerce")

    #     agg = df.groupby("patient_id", as_index=False)["maliganancy"].max()
    #     if method == "binary":
    #         agg["label"] = (agg["maliganancy"] >= malignant_threshold).astype(int)
    #     return agg
    
    # Generate CSV file from the above noudule dict data
    def generate_nodule_csv(self, nodules, output_csv):
        df = pd.DataFrame(nodules)
        df.to_csv(output_csv, index=False)

    # Load data from CSV file of nodule data into table 'patient_info' in MySQL database
    # Delete existing duplicate data the patient with same nodule id and different maliganancy, only keep the one with highest malignancy
    def load_data_from_csv(self, csv_path, conn, table_name):
        df = pd.read_csv(csv_path)
        cursor = conn.cursor()

        # Clear existing data from table
        delete_query = f"DELETE FROM {table_name}"
        cursor.execute(delete_query)
        conn.commit()

        # Load new data using executemany
        cols = list(df.columns)
        placeholders = ", ".join(["%s"] * len(cols))
        insert_sql = f"INSERT INTO {table_name} ({', '.join(cols)}) VALUES ({placeholders})"
        values = [tuple(x) for x in df.to_numpy()]
        cursor.executemany(insert_sql, values)
        conn.commit()
        print(f"Data from {csv_path} has been loaded into the database {table_name}.")

        # Remove duplicate rows (keep the highest malignancy for each patient_id + nodule_id)
        sql_query = '''delete e
                    from patient_info e
                    inner join (select patient_id, nodule_id, c.maliganancy , rank() over (partition by c.patient_id ,nodule_id order by c.maliganancy DESC) rn
                    from
                    (select distinct a.patient_id, a.nodule_id, maliganancy 
                    from patient_info a 
                    inner join 
                    (select patient_id, nodule_id ,count(1) 
                    from patient_info 
                    group by 1,2 having count(1) > 1) b on a.patient_id = b.patient_id and a.nodule_id = b.nodule_id)c
                    order by 1,4)d on e.patient_id = d.patient_id and e.nodule_id = d.nodule_id and e.maliganancy = d.maliganancy 
                    where rn = 2'''

        cursor.execute(sql_query)
        conn.commit()
        print("Duplicate records have been deleted from the database.")

    # load dir name to database for all patient and analyze missing data from XML dataset
    def load_file_name_to_db(self, folder_path, conn, table_name):
        file_names = []
        for file in os.listdir(folder_path):
            file_names.append({"patient_id": file})

        df = pd.DataFrame(file_names)

        cursor = conn.cursor()
        cursor.execute(f"DELETE FROM {table_name}")
        conn.commit()

        cols = list(df.columns)
        placeholders = ", ".join(["%s"] * len(cols))
        insert_sql = f"INSERT INTO {table_name} ({', '.join(cols)}) VALUES ({placeholders})"
        values = [tuple(x) for x in df.to_numpy()]
        cursor.executemany(insert_sql, values)
        conn.commit()

        print(f"File names from {folder_path} have been loaded into the database {table_name}.")

    # generate csv from table name to csv file
    def generate_csv_from_db(self, conn, table_name, output_csv):
        query = f"SELECT * FROM {table_name}"
        df = pd.read_sql(query, conn)
        df.to_csv(output_csv, index=False)
        print(f"Data from database {table_name} has been exported to {output_csv}.")

    # move image data into destination folder. folder structure patient_id/image.dcm
    def move_image_into_folder(self, conn, source_folder, dest_folder):
        query = f"SELECT distinct patient_id FROM patient_info"
        df = pd.read_sql(query, conn)
        patient_ids = df['patient_id'].tolist()
        for patient_id in patient_ids:
            source_path = os.path.join(source_folder, patient_id)
            dest_path = os.path.join(dest_folder, patient_id)
            if os.path.exists(source_path):
                os.makedirs(dest_path, exist_ok=True)
                for root, dirs, files in os.walk(source_path):
                    for file in files:
                        src_file = os.path.join(root, file)
                        if(src_file.endswith('.dcm')):
                            shutil.copy2(src_file, dest_path)
                            print(f"File {src_file} has been moved to {dest_path}.")
                        else:
                            print(f"File {src_file} is not a DICOM file and will be skipped.")

# main function to run the data preparation steps
def main(args=None):
    data_clss = Data_prepartion()
    print ("Loading LIDC-IDRI XML data...")
    root_dir = '/home/licongcong/Desktop/LIDC-IDRI_lung_images/manifest-1600709154662/LIDC-IDRI/'

    table_name = 'patient_info'
    file_table_name = 'temp_patient_id'

    # Load xml data into CSV file
    if args == 'LOAD_XML':
        nodules = data_clss.load_lidc_idri_xml_data(root_dir)
        data_clss.generate_nodule_csv(nodules, '/home/licongcong/Desktop/LIDC-IDRI_lung_images/manifest-1600709154662/nodule_data.csv')
        print(f"Total nodules loaded: {len(nodules)}")

    # elif args == 'LOAD_XML_PATIENT':
    #     nodules = data_clss.load_lidc_idri_xml_data(root_dir)
    #     patient_df = data_clss.aggregate_patient_labels(nodules, method="binary")
    #     patient_df.to_csv(
    #         "/home/licongcong/Desktop/LIDC-IDRI_lung_images/manifest-1600709154662/patient_labels.csv",
    #         index=False,
    #     )
    #     print(f"Total patients labeled: {len(patient_df)}")
    
    # LOAD XM data to patient_info table in database
    elif args == 'LOAD_CSV_TO_DB':
        conn = mysql.connector.connect(
            host='localhost',
            user='mmc',
            password='root',
            database='research'
        )
        data_clss.load_data_from_csv('/home/licongcong/Desktop/LIDC-IDRI_lung_images/manifest-1600709154662/nodule_data.csv', conn, table_name)
        conn.close()

    # Load file name into database for all patient and analyze missing data from XML
    elif args == 'LOAD_FILE_NAME_TO_DB':
        conn = mysql.connector.connect(
            host='localhost',
            user='mmc',
            password='root',
            database='research'
        )
        data_clss.load_file_name_to_db(root_dir, conn, file_table_name)
        conn.close()

    # Generate CSV file from database table 
    elif args == 'GENERATE_CSV_FROM_DB':
        conn = mysql.connector.connect(
            host='localhost',
            user='mmc',
            password='root',
            database='research'
        )
        data_clss.generate_csv_from_db(conn, table_name, '/home/licongcong/Desktop/LIDC-IDRI_lung_images/manifest-1600709154662/nodule_data_from_db.csv')
        conn.close()

    # image data into destination folder. folder structure patient_id/image.dcm
    elif args == 'MOVE_IMAGE':
        conn = mysql.connector.connect(
            host='localhost',
            user='mmc',
            password='root',
            database='research'
        )
        data_clss.move_image_into_folder(conn, root_dir, '/home/licongcong/Desktop/LIDC-IDRI_lung_images/manifest-1600709154662/LIDC_IDRI_Label')
        conn.close()

    else:
        print("Please provide a valid argument: LOAD_XML, LOAD_XML_PATIENT, LOAD_CSV_TO_DB, LOAD_FILE_NAME_TO_DB, or GENERATE_CSV_FROM_DB")

if __name__ == "__main__":
    args = sys.argv[1] if len(sys.argv) > 1 else None
    main(args)
