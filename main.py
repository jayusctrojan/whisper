from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
import os
import time
import logging
import tempfile
import aiofiles
from datetime import datetime

# Whisper imports
import openai
import whisper

# Supabase integration
try:
    from supabase import create_client, Client
    SUPABASE_AVAILABLE = True
    print("SUCCESS: Supabase imported successfully")
except Exception as e:
    print(f"WARNING: Could not import Supabase: {e}")
    SUPABASE_AVAILABLE = False

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Whisper Transcription Service", 
    version="1.0.0",
    description="Audio/video transcription service using OpenAI Whisper for AI course processing"
)

# Pydantic models
class TranscriptionRequest(BaseModel):
    language: Optional[str] = None
    model: Optional[str] = "whisper-1"
    response_format: Optional[str] = "text"

class TranscriptionResult(BaseModel):
    success: bool
    transcript: str
    filename: str
    duration: Optional[float] = None
    language: Optional[str] = None
    processing_time: float
    session_id: Optional[str] = None

# Supabase Transcription Logger
class TranscriptionLogger:
    """Logs transcription activities to Supabase"""
    
    def __init__(self):
        self.available = False
        
        if not SUPABASE_AVAILABLE:
            print("WARNING: Supabase not available, transcription logging disabled")
            return
            
        try:
            supabase_url = os.getenv("SUPABASE_URL")
            supabase_key = os.getenv("SUPABASE_ANON_KEY")
            
            if not supabase_url or not supabase_key:
                print("WARNING: Supabase credentials not found")
                return
                
            self.supabase: Client = create_client(supabase_url, supabase_key)
            self.available = True
            print("Supabase TranscriptionLogger initialized successfully")
        except Exception as e:
            print(f"ERROR initializing Supabase logger: {e}")
            self.available = False
    
    def log_transcription_start(self, filename: str, file_size: int, model: str) -> str:
        """Log the start of transcription"""
        if not self.available:
            return "logger_unavailable"
            
        try:
            session_id = f"trans_{int(time.time())}_{hash(filename)}"
            
            data = {
                "session_id": session_id,
                "filename": filename,
                "file_size_bytes": file_size,
                "model_used": model,
                "status": "processing",
                "started_at": datetime.now().isoformat(),
                "service": "whisper"
            }
            
            result = self.supabase.table("transcription_log").insert(data).execute()
            return session_id
        except Exception as e:
            print(f"Error logging transcription start: {e}")
            return "logging_failed"
    
    def log_transcription_complete(self, session_id: str, transcript_length: int, 
                                 language: str, duration: float, processing_time: float,
                                 success: bool = True, error_message: str = None):
        """Log the completion of transcription"""
        if not self.available or session_id in ["logger_unavailable", "logging_failed"]:
            return
            
        try:
            update_data = {
                "status": "completed" if success else "failed",
                "transcript_length": transcript_length,
                "detected_language": language,
                "audio_duration_seconds": duration,
                "processing_time_seconds": processing_time,
                "completed_at": datetime.now().isoformat()
            }
            
            if error_message:
                update_data["error_message"] = error_message
            
            self.supabase.table("transcription_log").update(update_data).eq("session_id", session_id).execute()
        except Exception as e:
            print(f"Error logging transcription completion: {e}")

# Initialize global logger
try:
    transcription_logger = TranscriptionLogger()
    print("Global transcription logger initialized")
except Exception as e:
    print(f"Failed to initialize transcription logger: {e}")
    transcription_logger = None

class WhisperTranscriber:
    """Core transcription class using OpenAI Whisper API"""
    
    def __init__(self):
        self.client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.supported_formats = ['mp3', 'mp4', 'mpeg', 'mpga', 'm4a', 'wav', 'webm']
        logger.info("WhisperTranscriber initialized with OpenAI API")
    
    def transcribe_file(self, file_path: str, filename: str, language: str = None, 
                       model: str = "whisper-1") -> Dict[str, Any]:
        """Transcribe audio/video file using OpenAI Whisper API"""
        
        # Log transcription start
        file_size = os.path.getsize(file_path)
        session_id = transcription_logger.log_transcription_start(filename, file_size, model) if transcription_logger else None
        
        start_time = time.time()
        
        try:
            with open(file_path, "rb") as audio_file:
                # Call OpenAI Whisper API
                transcript = self.client.audio.transcriptions.create(
                    model=model,
                    file=audio_file,
                    language=language,
                    response_format="verbose_json"
                )
            
            processing_time = time.time() - start_time
            
            # Extract information from response
            result = {
                "success": True,
                "transcript": transcript.text,
                "filename": filename,
                "language": transcript.language if hasattr(transcript, 'language') else language,
                "duration": transcript.duration if hasattr(transcript, 'duration') else None,
                "processing_time": processing_time,
                "session_id": session_id,
                "model_used": model
            }
            
            # Log successful completion
            if transcription_logger:
                transcription_logger.log_transcription_complete(
                    session_id, 
                    len(transcript.text), 
                    result["language"], 
                    result["duration"],
                    processing_time,
                    success=True
                )
            
            return result
            
        except Exception as e:
            processing_time = time.time() - start_time
            
            # Log failed completion
            if transcription_logger:
                transcription_logger.log_transcription_complete(
                    session_id, 0, "", 0, processing_time, success=False, error_message=str(e)
                )
            
            logger.error(f"Error transcribing {filename}: {str(e)}")
            return {
                "success": False,
                "error": str(e),
                "filename": filename,
                "processing_time": processing_time,
                "session_id": session_id
            }

# Initialize transcriber
transcriber = WhisperTranscriber()

@app.get("/")
async def root():
    return {
        "service": "Whisper Transcription Service",
        "status": "healthy",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "transcribe": "/transcribe",
            "stats": "/stats/transcription"
        },
        "supported_formats": transcriber.supported_formats,
        "features": [
            "Audio transcription",
            "Video transcription", 
            "Multi-language support",
            "Course content processing",
            "Supabase logging"
        ]
    }

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "service": "Whisper Transcription Service",
        "timestamp": datetime.now().isoformat(),
        "openai_configured": bool(os.getenv("OPENAI_API_KEY")),
        "supabase_configured": bool(os.getenv("SUPABASE_URL") and os.getenv("SUPABASE_ANON_KEY")),
        "supabase_logging": getattr(transcription_logger, 'available', False) if transcription_logger else False,
        "supported_formats": transcriber.supported_formats
    }

@app.post("/transcribe")
async def transcribe_audio(
    file: UploadFile = File(...),
    language: Optional[str] = Form(None),
    model: Optional[str] = Form("whisper-1")
):
    """Transcribe uploaded audio/video file"""
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided")
    
    # Check file format
    file_extension = file.filename.split('.')[-1].lower() if '.' in file.filename else ''
    if file_extension not in transcriber.supported_formats:
        raise HTTPException(
            status_code=400, 
            detail=f"Unsupported file format. Supported: {', '.join(transcriber.supported_formats)}"
        )
    
    # Check file size (OpenAI limit is 25MB)
    file_content = await file.read()
    if len(file_content) > 25 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File too large. Maximum size is 25MB")
    
    try:
        # Save temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix=f".{file_extension}") as tmp_file:
            tmp_file.write(file_content)
            tmp_file_path = tmp_file.name
        
        # Transcribe
        result = transcriber.transcribe_file(tmp_file_path, file.filename, language, model)
        
        # Clean up
        os.unlink(tmp_file_path)
        
        if not result["success"]:
            raise HTTPException(status_code=500, detail=result.get("error", "Transcription failed"))
        
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        # Clean up temp file if it exists
        try:
            os.unlink(tmp_file_path)
        except:
            pass
        
        logger.error(f"Error processing file {file.filename}: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Processing error: {str(e)}")

@app.get("/stats/transcription")
async def get_transcription_statistics(days: int = 7):
    """Get transcription statistics from Supabase"""
    if not transcription_logger or not transcription_logger.available:
        return {
            "error": "Transcription logging not available",
            "supabase_configured": SUPABASE_AVAILABLE
        }
    
    try:
        # Calculate date threshold
        from datetime import timedelta
        threshold = (datetime.now() - timedelta(days=days)).isoformat()
        
        # Query transcription logs
        result = transcription_logger.supabase.table("transcription_log").select("*").gte("started_at", threshold).execute()
        
        if not result.data:
            return {
                "success": True,
                "statistics": {"total_transcriptions": 0, "days": days},
                "service": "whisper",
                "timestamp": datetime.now().isoformat()
            }
        
        total_transcriptions = len(result.data)
        successful_transcriptions = len([r for r in result.data if r.get("status") == "completed"])
        total_audio_minutes = sum([r.get("audio_duration_seconds", 0) for r in result.data]) / 60
        avg_processing_time = sum([r.get("processing_time_seconds", 0) for r in result.data]) / total_transcriptions if total_transcriptions > 0 else 0
        
        return {
            "success": True,
            "statistics": {
                "total_transcriptions": total_transcriptions,
                "successful_transcriptions": successful_transcriptions,
                "success_rate": (successful_transcriptions / total_transcriptions * 100) if total_transcriptions > 0 else 0,
                "total_audio_minutes": round(total_audio_minutes, 2),
                "avg_processing_time": round(avg_processing_time, 2),
                "days": days
            },
            "service": "whisper",
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Error getting transcription statistics: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error retrieving statistics: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)