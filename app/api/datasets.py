from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form
from sqlalchemy.ext.asyncio import AsyncSession
from typing import List, Optional
from uuid import UUID

from app.core.database import get_db
from app.core.security import get_current_user
from app.services.dataset_service import dataset_service
from app.models.schemas import DatasetResponse

router = APIRouter(prefix="/datasets", tags=["Datasets"])


@router.post("/upload", response_model=DatasetResponse, status_code=201)
async def upload_dataset(
    file: UploadFile = File(...),
    name: str = Form(...),
    description: Optional[str] = Form(None),
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are supported")

    contents = await file.read()
    if len(contents) > 50 * 1024 * 1024:   # 50 MB hard limit
        raise HTTPException(status_code=413, detail="File exceeds 50 MB limit")

    dataset = await dataset_service.ingest_csv(
        db,
        file_bytes=contents,
        filename=file.filename,
        dataset_name=name,
        description=description,
        owner_id=current_user["user_id"],
    )
    return DatasetResponse.model_validate(dataset)


@router.get("/", response_model=List[DatasetResponse])
async def list_datasets(
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    datasets = await dataset_service.list_datasets(db, current_user["user_id"])
    return [DatasetResponse.model_validate(d) for d in datasets]


@router.get("/{dataset_id}", response_model=DatasetResponse)
async def get_dataset(
    dataset_id: UUID,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    dataset = await dataset_service.get_dataset(db, dataset_id, current_user["user_id"])
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")
    return DatasetResponse.model_validate(dataset)


@router.get("/{dataset_id}/preview")
async def preview_dataset(
    dataset_id: UUID,
    limit: int = 50,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    return await dataset_service.preview_data(db, dataset_id, current_user["user_id"], limit)


@router.delete("/{dataset_id}", status_code=204)
async def delete_dataset(
    dataset_id: UUID,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    deleted = await dataset_service.delete_dataset(db, dataset_id, current_user["user_id"])
    if not deleted:
        raise HTTPException(status_code=404, detail="Dataset not found")
