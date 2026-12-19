      SUBROUTINE LIMIT_TARGET_TIME_STEP(NCYCLE,TT,DT2)
C-------------------------------------------------------------------
C     In force-probe/correction modes, keep the explicit step from
C     stepping over target table times. The table is loaded once and
C     cached in memory; later calls only search the cached time grid.
C
C     This routine does not change nodal state or force. It only
C     shortens DT2 when TT+DT2 would pass the next table time.
C-------------------------------------------------------------------
#include      "implicit_f.inc"

      INTEGER NCYCLE
      my_real TT,DT2

      INTEGER IOS,IOS2,CYC,NID,I,NTCOUNT,IT
      my_real TIN,LAST,TOL,DIFF,TNEXT,TEPS
      CHARACTER*512 LINE,BUF,FNAME
      LOGICAL PROBE_MODE,CORRECT_MODE,FOUND,HASLAST,FREE_TIME,LOAD_GRID
      LOGICAL PLAN_EVENTS

      LOGICAL INIT_DONE
      INTEGER NTARGET
      SAVE INIT_DONE,NTARGET
      DATA INIT_DONE /.FALSE./
      DATA NTARGET /0/

      my_real, ALLOCATABLE, SAVE :: TIMES(:)

      INQUIRE(FILE='force_probe_mode.on',EXIST=PROBE_MODE)
      INQUIRE(FILE='force_correct_mode.on',EXIST=CORRECT_MODE)
      IF (.NOT.PROBE_MODE .AND. .NOT.CORRECT_MODE) RETURN
      INQUIRE(FILE='corrected_free_time.on',EXIST=FREE_TIME)
      INQUIRE(FILE='correction_load_grid.on',EXIST=LOAD_GRID)
      IF (FREE_TIME.AND.LOAD_GRID)
     .  STOP 'CF: choose free-time or load-grid, not both'
      IF (CORRECT_MODE.AND..NOT.PROBE_MODE.AND.FREE_TIME) RETURN

      IF (PROBE_MODE) THEN
        FNAME = 'target_kinematics.txt'
      ELSE
        FNAME = 'correction_force.txt'
        IF (LOAD_GRID) FNAME = 'correction_load_grid.txt'
      ENDIF

      IF (.NOT.INIT_DONE) THEN
        TEPS = 1.0D-15
        NTCOUNT = 0
        HASLAST = .FALSE.
        LAST = 0.0D0
        CYC = NCYCLE

        OPEN(989,FILE=FNAME,STATUS='OLD',IOSTAT=IOS)
        IF (IOS.NE.0) STOP 'CF: cannot open step-control table'
 100    CONTINUE
        READ(989,'(A)',IOSTAT=IOS) LINE
        IF (IOS.NE.0) GOTO 110
        BUF = ADJUSTL(LINE)
        IF (LEN_TRIM(BUF).EQ.0) GOTO 100
        IF (BUF(1:1).EQ.'#') GOTO 100
        READ(BUF,*,IOSTAT=IOS2) CYC,TIN,NID
        IF (IOS2.NE.0) GOTO 100
        IF (.NOT.HASLAST .OR. TIN.NE.LAST) THEN
          NTCOUNT = NTCOUNT + 1
          LAST = TIN
          HASLAST = .TRUE.
        ENDIF
        GOTO 100
 110    CONTINUE
        CLOSE(989)
        IF (NTCOUNT.LE.0) RETURN

        ALLOCATE(TIMES(NTCOUNT))
        IT = 0
        HASLAST = .FALSE.
        LAST = 0.0D0
        OPEN(989,FILE=FNAME,STATUS='OLD',IOSTAT=IOS)
        IF (IOS.NE.0) STOP 'CF: cannot open step-control table'
 120    CONTINUE
        READ(989,'(A)',IOSTAT=IOS) LINE
        IF (IOS.NE.0) GOTO 130
        BUF = ADJUSTL(LINE)
        IF (LEN_TRIM(BUF).EQ.0) GOTO 120
        IF (BUF(1:1).EQ.'#') GOTO 120
        READ(BUF,*,IOSTAT=IOS2) CYC,TIN,NID
        IF (IOS2.NE.0) GOTO 120
        IF (.NOT.HASLAST .OR. TIN.NE.LAST) THEN
          IT = IT + 1
          TIMES(IT) = TIN
          LAST = TIN
          HASLAST = .TRUE.
        ENDIF
        GOTO 120
 130    CONTINUE
        CLOSE(989)
        NTARGET = IT
        INIT_DONE = .TRUE.
      ENDIF

      IF (NTARGET.LE.0) RETURN

C     Only machine-scale equality may skip a table event.
      TOL = 64*EPSILON(TT)*MAX(ABS(TT),ABS(TIMES(NTARGET)),
     .      TINY(TT))
      FOUND = .FALSE.
      TNEXT = 0.0D0
      DO I=1,NTARGET
        IF (TIMES(I).GT.TT+TOL) THEN
          TNEXT = TIMES(I)
          FOUND = .TRUE.
          GOTO 200
        ENDIF
      ENDDO
 200  CONTINUE
      IF (.NOT.FOUND) RETURN

      DIFF = TNEXT - TT
      INQUIRE(FILE='event_planning.on',EXIST=PLAN_EVENTS)
      IF (PLAN_EVENTS) THEN
        CALL CF_PLAN_EVENT_STEP(DIFF,DT2)
        RETURN
      ENDIF
      IF (DIFF.GT.TOL .AND. DIFF.LT.DT2-TOL) THEN
        DT2 = DIFF
      ENDIF

      RETURN
      END


      SUBROUTINE CF_PLAN_EVENT_STEP(DIST,STEP)
#include "implicit_f.inc"
      my_real DIST,STEP
C     Split the last two steps before an event; retain the native cap.
      IF (DIST.LE.0.0D0.OR.STEP.LE.0.0D0)
     .  STOP 'CF: nonpositive event distance or step'
      IF (DIST.LE.STEP) THEN
        STEP=DIST
      ELSEIF (DIST.LT.2.0D0*STEP) THEN
        STEP=0.5D0*DIST
      ENDIF
      END
