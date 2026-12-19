      SUBROUTINE APPLY_TARGET_STATE(NUMNOD,NCYCLE,TT,X,D,V)
C-------------------------------------------------------------------
C     Force-probe hook: overwrite the coarse-model nodal state with
C     target kinematics before OpenRadioss computes forces.
C
C     Active only when file force_probe_mode.on exists in run dir.
C     File read from the run directory:
C       target_kinematics.txt
C
C     Expected columns:
C       cycle time node_id x y dx dy vx vy ax ay
C
C     The state is selected by physical time TT. If TT falls between
C     two target rows for a node, x/d/v are linearly interpolated.
C     The table is loaded once and cached in memory.
C-------------------------------------------------------------------
#include      "implicit_f.inc"

      INTEGER NUMNOD,NCYCLE
      my_real TT
      my_real X(3,*),D(3,*),V(3,*)

      INTEGER IOS,IOS2,CYC,NID,N,I,IT,NTCOUNT,I0,I1
      my_real TIN,XT,YT,DXT,DYT,VXT,VYT,AXT,AYT
      my_real LAST,TEPS,TOL,DEN,ALPHA
      CHARACTER*512 LINE,BUF
      LOGICAL PROBE_MODE,HASLAST

      LOGICAL INIT_DONE
      INTEGER NTARGET
      SAVE INIT_DONE,NTARGET
      DATA INIT_DONE /.FALSE./
      DATA NTARGET /0/

      my_real, ALLOCATABLE, SAVE :: TIMES(:)
      my_real, ALLOCATABLE, SAVE :: XTAB(:,:),YTAB(:,:)
      my_real, ALLOCATABLE, SAVE :: DXTAB(:,:),DYTAB(:,:)
      my_real, ALLOCATABLE, SAVE :: VXTAB(:,:),VYTAB(:,:)
      LOGICAL, ALLOCATABLE, SAVE :: HAVE(:,:)

      INQUIRE(FILE='force_probe_mode.on',EXIST=PROBE_MODE)
      IF (.NOT.PROBE_MODE) RETURN

      IF (.NOT.INIT_DONE) THEN
        TEPS = 1.0D-15
        NTCOUNT = 0
        HASLAST = .FALSE.
        LAST = 0.0D0
        CYC = NCYCLE

        OPEN(990,FILE='target_kinematics.txt',STATUS='OLD',
     .       IOSTAT=IOS)
        IF (IOS.NE.0) STOP 'CF: cannot open time table'
 100    CONTINUE
        READ(990,'(A)',IOSTAT=IOS) LINE
        IF (IOS.NE.0) GOTO 110
        BUF = ADJUSTL(LINE)
        IF (LEN_TRIM(BUF).EQ.0) GOTO 100
        IF (BUF(1:1).EQ.'#') GOTO 100
        READ(BUF,*,IOSTAT=IOS2) CYC,TIN,NID,XT,YT,DXT,DYT,
     .                          VXT,VYT,AXT,AYT
        IF (IOS2.NE.0) STOP 'CF: malformed time-table row'
        IF (HASLAST.AND.TIN.LT.LAST)
     .    STOP 'CF: unordered time table'
        IF (.NOT.HASLAST .OR. TIN.NE.LAST) THEN
          NTCOUNT = NTCOUNT + 1
          LAST = TIN
          HASLAST = .TRUE.
        ENDIF
        GOTO 100
 110    CONTINUE
        CLOSE(990)
        IF (NTCOUNT.LE.0) RETURN

        ALLOCATE(TIMES(NTCOUNT))
        ALLOCATE(XTAB(NUMNOD,NTCOUNT),YTAB(NUMNOD,NTCOUNT))
        ALLOCATE(DXTAB(NUMNOD,NTCOUNT),DYTAB(NUMNOD,NTCOUNT))
        ALLOCATE(VXTAB(NUMNOD,NTCOUNT),VYTAB(NUMNOD,NTCOUNT))
        ALLOCATE(HAVE(NUMNOD,NTCOUNT))
        HAVE = .FALSE.
        XTAB = 0.0D0
        YTAB = 0.0D0
        DXTAB = 0.0D0
        DYTAB = 0.0D0
        VXTAB = 0.0D0
        VYTAB = 0.0D0

        IT = 0
        HASLAST = .FALSE.
        LAST = 0.0D0
        OPEN(990,FILE='target_kinematics.txt',STATUS='OLD',
     .       IOSTAT=IOS)
        IF (IOS.NE.0) STOP 'CF: cannot open time table'
 120    CONTINUE
        READ(990,'(A)',IOSTAT=IOS) LINE
        IF (IOS.NE.0) GOTO 130
        BUF = ADJUSTL(LINE)
        IF (LEN_TRIM(BUF).EQ.0) GOTO 120
        IF (BUF(1:1).EQ.'#') GOTO 120
        READ(BUF,*,IOSTAT=IOS2) CYC,TIN,NID,XT,YT,DXT,DYT,
     .                          VXT,VYT,AXT,AYT
        IF (IOS2.NE.0) STOP 'CF: malformed time-table row'
        IF (NID.LT.1 .OR. NID.GT.NUMNOD)
     .    STOP 'CF: invalid internal node id'
        IF (.NOT.HASLAST .OR. TIN.NE.LAST) THEN
          IT = IT + 1
          TIMES(IT) = TIN
          LAST = TIN
          HASLAST = .TRUE.
        ENDIF
        IF (HAVE(NID,IT)) STOP 'CF: duplicate node at time'
        XTAB(NID,IT) = XT
        YTAB(NID,IT) = YT
        DXTAB(NID,IT) = DXT
        DYTAB(NID,IT) = DYT
        VXTAB(NID,IT) = VXT
        VYTAB(NID,IT) = VYT
        HAVE(NID,IT) = .TRUE.
        GOTO 120
 130    CONTINUE
        CLOSE(990)
        IF (.NOT.ALL(HAVE)) STOP 'CF: incomplete nodal time frame'
        NTARGET = IT
        INIT_DONE = .TRUE.
      ENDIF

      IF (NTARGET.LE.0) RETURN

      CALL CF_TIME_BRACKET(NTARGET,TIMES,TT,I0,I1,ALPHA)
    
      DO N=1,NUMNOD
        IF (HAVE(N,I0) .AND. HAVE(N,I1)) THEN
          X(1,N) = XTAB(N,I0) + ALPHA*(XTAB(N,I1)-XTAB(N,I0))
          X(2,N) = YTAB(N,I0) + ALPHA*(YTAB(N,I1)-YTAB(N,I0))
          D(1,N) = DXTAB(N,I0) + ALPHA*(DXTAB(N,I1)-DXTAB(N,I0))
          D(2,N) = DYTAB(N,I0) + ALPHA*(DYTAB(N,I1)-DYTAB(N,I0))
          V(1,N) = VXTAB(N,I0) + ALPHA*(VXTAB(N,I1)-VXTAB(N,I0))
          V(2,N) = VYTAB(N,I0) + ALPHA*(VYTAB(N,I1)-VYTAB(N,I0))
        ENDIF
      ENDDO

      RETURN
      END
