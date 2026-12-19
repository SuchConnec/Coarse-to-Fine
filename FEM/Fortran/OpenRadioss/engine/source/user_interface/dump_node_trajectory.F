      SUBROUTINE DUMP_NODE_TRAJECTORY(NUMNOD,NCYCLE,TT,X,D,V,A)
C-------------------------------------------------------------------
C     Optional sparse, physical-time nodal trajectory output hook.
C
C     Activation:
C       dump_node_trajectory.on
C
C     Optional configuration:
C       dump_node_coordinates.txt     external_id initial_x initial_y
C       dump_node_ids.txt             legacy internal node id per line
C       dump_node_trajectory_dt.txt   physical sampling interval [s]
C
C     Without optional configuration this preserves the legacy behavior:
C     all nodes are written on every solver cycle.  Activation and config
C     files are checked once, and the output unit stays open, so disabled
C     hooks and sparse training output do not pay per-cycle OPEN/CLOSE cost.
C-------------------------------------------------------------------
#include      "implicit_f.inc"

      INTEGER NUMNOD,NCYCLE
      my_real TT
      my_real X(3,*),D(3,*),V(3,*),A(3,*)

      INTEGER MAXWATCH
      PARAMETER (MAXWATCH=200000)
      INTEGER IOS,IOS2,N,I,NWATCH,WATCH(MAXWATCH),OUT_ID(MAXWATCH)
      INTEGER NSAMPLE,BEST_N
      my_real SAMPLE_DT,NEXT_TIME,TOL,TARGET_X(MAXWATCH)
      my_real TARGET_Y(MAXWATCH),DX0,DY0,DIST2,BEST_DIST2
      LOGICAL ACTIVE,ACTIVE_CHECKED,INIT_DONE,CFG_EXISTS,WATCH_ALL
      LOGICAL NEED_MAP
      CHARACTER*512 LINE,BUF

      SAVE ACTIVE,ACTIVE_CHECKED,INIT_DONE,WATCH_ALL,NWATCH,WATCH
      SAVE OUT_ID,TARGET_X,TARGET_Y,NEED_MAP
      SAVE SAMPLE_DT,NEXT_TIME,NSAMPLE
      DATA ACTIVE /.FALSE./
      DATA ACTIVE_CHECKED /.FALSE./
      DATA INIT_DONE /.FALSE./
      DATA WATCH_ALL /.TRUE./
      DATA NEED_MAP /.FALSE./
      DATA NWATCH /0/
      DATA SAMPLE_DT /0.0D0/
      DATA NEXT_TIME /0.0D0/
      DATA NSAMPLE /0/

      IF (.NOT.ACTIVE_CHECKED) THEN
        INQUIRE(FILE='dump_node_trajectory.on',EXIST=ACTIVE)
        IF (ACTIVE) THEN
          INQUIRE(FILE='dump_node_coordinates.txt',EXIST=CFG_EXISTS)
          IF (CFG_EXISTS) THEN
            WATCH_ALL = .FALSE.
            NEED_MAP = .TRUE.
            OPEN(994,FILE='dump_node_coordinates.txt',STATUS='OLD',
     .           IOSTAT=IOS)
            IF (IOS.EQ.0) THEN
 100          CONTINUE
              READ(994,'(A)',IOSTAT=IOS) LINE
              IF (IOS.NE.0) GOTO 110
              BUF = ADJUSTL(LINE)
              IF (LEN_TRIM(BUF).EQ.0) GOTO 100
              IF (BUF(1:1).EQ.'#') GOTO 100
              IF (NWATCH.LT.MAXWATCH) THEN
                READ(BUF,*,IOSTAT=IOS2) N,DX0,DY0
                IF (IOS2.EQ.0) THEN
                  NWATCH = NWATCH + 1
                  OUT_ID(NWATCH) = N
                  TARGET_X(NWATCH) = DX0
                  TARGET_Y(NWATCH) = DY0
                ENDIF
              ENDIF
              GOTO 100
 110          CONTINUE
              CLOSE(994)
            ENDIF
            IF (NWATCH.LE.0) THEN
              WATCH_ALL = .TRUE.
              NEED_MAP = .FALSE.
            ENDIF
          ELSE
            INQUIRE(FILE='dump_node_ids.txt',EXIST=CFG_EXISTS)
            IF (CFG_EXISTS) THEN
              WATCH_ALL = .FALSE.
              OPEN(994,FILE='dump_node_ids.txt',STATUS='OLD',
     .             IOSTAT=IOS)
              IF (IOS.EQ.0) THEN
 120            CONTINUE
                READ(994,'(A)',IOSTAT=IOS) LINE
                IF (IOS.NE.0) GOTO 130
                BUF = ADJUSTL(LINE)
                IF (LEN_TRIM(BUF).EQ.0) GOTO 120
                IF (BUF(1:1).EQ.'#') GOTO 120
                READ(BUF,*,IOSTAT=IOS2) N
                IF (IOS2.EQ.0 .AND. N.GE.1 .AND. N.LE.NUMNOD) THEN
                  IF (NWATCH.LT.MAXWATCH) THEN
                    NWATCH = NWATCH + 1
                    WATCH(NWATCH) = N
                    OUT_ID(NWATCH) = N
                  ENDIF
                ENDIF
                GOTO 120
 130            CONTINUE
                CLOSE(994)
              ENDIF
              IF (NWATCH.LE.0) WATCH_ALL = .TRUE.
            ENDIF
          ENDIF

          INQUIRE(FILE='dump_node_trajectory_dt.txt',
     .            EXIST=CFG_EXISTS)
          IF (CFG_EXISTS) THEN
            OPEN(995,FILE='dump_node_trajectory_dt.txt',
     .           STATUS='OLD',IOSTAT=IOS)
            IF (IOS.EQ.0) THEN
              READ(995,*,IOSTAT=IOS2) SAMPLE_DT
              CLOSE(995)
              IF (IOS2.NE.0 .OR. SAMPLE_DT.LT.0.0D0)
     .          SAMPLE_DT = 0.0D0
            ENDIF
          ENDIF
        ENDIF
        ACTIVE_CHECKED = .TRUE.
      ENDIF
      IF (.NOT.ACTIVE) RETURN

      IF (NEED_MAP) THEN
        DO I=1,NWATCH
          BEST_N = 0
          BEST_DIST2 = 1.0D99
          DO N=1,NUMNOD
            DX0 = X(1,N) - TARGET_X(I)
            DY0 = X(2,N) - TARGET_Y(I)
            DIST2 = DX0*DX0 + DY0*DY0
            IF (DIST2.LT.BEST_DIST2) THEN
              BEST_DIST2 = DIST2
              BEST_N = N
            ENDIF
          ENDDO
          IF (BEST_N.LE.0 .OR. BEST_DIST2.GT.1.0D-16) THEN
            ACTIVE = .FALSE.
            RETURN
          ENDIF
          WATCH(I) = BEST_N
        ENDDO
        NEED_MAP = .FALSE.
      ENDIF

      IF (.NOT.INIT_DONE) THEN
        OPEN(993,FILE='nodal_trajectory.txt',STATUS='REPLACE',
     .       IOSTAT=IOS)
        IF (IOS.NE.0) THEN
          ACTIVE = .FALSE.
          RETURN
        ENDIF
        WRITE(993,'(A)')
     .    '# cycle time node_id x y dx dy vx vy ax ay'
        INIT_DONE = .TRUE.
      ENDIF

      IF (SAMPLE_DT.GT.0.0D0) THEN
        TOL = MAX(1.0D-14,1.0D-8*SAMPLE_DT)
        IF (TT+TOL.LT.NEXT_TIME) RETURN
      ENDIF

      IF (WATCH_ALL) THEN
        DO N=1,NUMNOD
          WRITE(993,*) NCYCLE,TT,N,X(1,N),X(2,N),D(1,N),D(2,N),
     .                 V(1,N),V(2,N),A(1,N),A(2,N)
        ENDDO
      ELSE
        DO I=1,NWATCH
          N = WATCH(I)
          WRITE(993,*) NCYCLE,TT,OUT_ID(I),X(1,N),X(2,N),
     .                 D(1,N),D(2,N),
     .                 V(1,N),V(2,N),A(1,N),A(2,N)
        ENDDO
      ENDIF

      NSAMPLE = NSAMPLE + 1
      IF (MOD(NSAMPLE,50).EQ.0) FLUSH(993)
      IF (SAMPLE_DT.GT.0.0D0) THEN
 200    CONTINUE
        IF (NEXT_TIME.LE.TT+TOL) THEN
          NEXT_TIME = NEXT_TIME + SAMPLE_DT
          GOTO 200
        ENDIF
      ENDIF

      RETURN
      END
