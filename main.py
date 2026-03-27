import sys
from pipeline.webcam_stream import StreamPipeline

def main():
    print("Initializing Smart Classroom Analytics...")
    pipeline = StreamPipeline()
    pipeline.run()

if __name__ == "__main__":
    main()
