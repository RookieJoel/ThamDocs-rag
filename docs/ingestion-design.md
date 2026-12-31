# Ingestion pipeline design

## Flow

```mermaid
flowchart TD
    A["PDF ใน data/raw"] --> B{"เคยเก็บเนื้อหานี้แล้ว?<br/>(hash ของไฟล์ + pipeline version)"}
    B -- "ใช่" --> S["ข้าม"]
    B -- "ไม่" --> C["Docling อ่านทั้งไฟล์"]
    C -- "อ่านไม่สำเร็จ" --> F["บันทึกว่า failed<br/>รันครั้งหน้าลองใหม่"]
    C -- "สำเร็จ" --> D["แยกเป็นชิ้นตามลำดับการอ่าน<br/>ข้อความ / ตาราง / รูป"]
    D --> E{"ตรวจทีละหน้า"}
    E -- "ผ่าน" --> G["หน้า ok"]
    E -- "น่าสงสัย" --> H["หน้า quarantined<br/>พร้อมเหตุผล"]
    G --> T["บันทึกทั้งไฟล์ในครั้งเดียว<br/>SQLite + โฟลเดอร์รูป"]
    H --> T
    T --> U["ขั้นถัดไปอ่านได้<br/>เฉพาะหน้า ok"]
    U -.-> N1["ยังไม่ทำ: chunk → embedding → search"]
    H -.-> N2["ยังไม่ทำ: ให้ AI อ่านหน้าซ้ำ"]
    classDef good fill:#dff5e3,stroke:#2e7d32,color:#111
    classDef bad fill:#fde7e4,stroke:#c0392b,color:#111
    classDef later fill:#f2f2f2,stroke:#999,color:#555,stroke-dasharray:4 3
    class G,U good
    class H,F bad
    class N1,N2 later
```

## Stored data

```mermaid
erDiagram
    documents ||--o{ pages : "มีหลายหน้า"
    pages ||--o{ elements : "มีหลายชิ้น"
    documents {
        text doc_id PK "hash ของเนื้อหาไฟล์"
        text source_name "ชื่อไฟล์"
        text status "stored หรือ failed"
        text error "ทำไมรอบล่าสุดไม่สำเร็จ"
        text pipeline_version "รุ่นของ pipeline ที่อ่านไฟล์นี้"
        text ingested_at "เวลาที่บันทึก (UTC)"
    }
    pages {
        text doc_id PK "ไฟล์ไหน"
        int page_no PK "หน้าที่"
        text status "ok หรือ quarantined"
        text reasons "ทำไมถูกกัก (JSON)"
    }
    elements {
        text doc_id PK "ไฟล์ไหน"
        int position PK "ลำดับการอ่าน"
        int page_no "หน้าที่"
        text kind "text, table, figure"
        text section "หัวข้อที่อยู่"
        text content "ข้อความ หรือคำบรรยายของตาราง/รูป"
        text cells "ช่องตาราง (JSON)"
        text image_path "ไฟล์รูป นับจาก data/store"
    }
```

ฐานข้อมูลอยู่ที่ `data/store/ingestion.db` รูปอยู่ที่ `data/store/assets/<doc_id>/<pipeline_version>/`

- `status` เป็น `stored` แต่ `error` มีข้อความ แปลว่าอ่านด้วย pipeline รุ่นใหม่ไม่สำเร็จ ผลของรุ่นเก่ายังใช้ได้อยู่
- ถ้าลบหรือแก้ PDF ใน `data/raw` ผลเดิมยังอยู่ใน store เพราะไฟล์ที่แก้แล้วมี hash ใหม่ จึงนับเป็นคนละไฟล์

## Run it

รันจาก root ของ repo:

```bash
~/.venvs/rag/bin/python data_ingestion_pipeline/ingestion.py
```

- รันซ้ำได้ ไฟล์ที่เก็บแล้วจะถูกข้าม ไฟล์ที่ failed จะถูกลองใหม่
- ตอนจบจะบอกจำนวน stored / skipped / failed และหน้าที่ถูกกักพร้อมเหตุผล ถ้ามีไฟล์ failed จะ exit 1
- ถ้าแก้ `parse.py` หรือ `checks.py` แล้วผลเปลี่ยน ให้เปลี่ยน `PIPELINE_VERSION` ใน `ingestion.py` เพื่อให้อ่านทุกไฟล์ใหม่
- ถ้าแก้ schema ใน `store.py` ให้ลบ `data/store` แล้วรันใหม่
- เลือกโฟลเดอร์เองได้ด้วย `--raw-dir` และ `--store-dir`

## Read the result

ขั้นถัดไปให้อ่านจาก view `ready_elements` เท่านั้น view นี้มีเฉพาะชิ้นที่อยู่ในหน้า ok

```bash
sqlite3 data/store/ingestion.db "
  SELECT source_name, page_no, kind, section, content
  FROM ready_elements ORDER BY doc_id, position LIMIT 20"
```

ดูหน้าที่ถูกกัก:

```bash
sqlite3 data/store/ingestion.db "
  SELECT source_name, page_no, reasons
  FROM pages JOIN documents USING (doc_id) WHERE pages.status = 'quarantined'"
```
